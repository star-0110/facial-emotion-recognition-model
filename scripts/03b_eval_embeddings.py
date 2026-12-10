import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import RafDbArrowDataset


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows safely."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def eval_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    names: list[str],
    neutral_id: int,
) -> dict[str, Any]:
    """Compute overall accuracy, macro-F1, per-class recall, confusion matrix, and neutral-vs-rest acc."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    recalls = recall_score(y_true, y_pred, labels=list(range(len(names))), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    neu_true = (y_true == neutral_id)
    neu_pred = (y_pred == neutral_id)
    neu_vs_rest_acc = float((neu_true == neu_pred).mean())
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_recall": {names[i]: float(recalls[i]) for i in range(len(names))},
        "neutral_recall": float(recalls[neutral_id]),
        "neutral_vs_rest_acc": neu_vs_rest_acc,
        "confusion_matrix": cm.tolist(),
    }


def load_mode(out_dir: Path, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load train/test embeddings and labels for one mode."""
    d = out_dir / "embeddings" / mode
    x_tr = np.load(d / "train_embeddings.npy")
    y_tr = np.load(d / "train_labels.npy")
    x_te = np.load(d / "test_embeddings.npy")
    y_te = np.load(d / "test_labels.npy")
    return x_tr, y_tr, x_te, y_te


def main() -> None:
    """Run Phase 3 baselines, leakage check, t-SNE, label-noise CV, and write phase3_report.md."""
    parser = argparse.ArgumentParser(description="Evaluate saved DINOv3 embeddings.")
    parser.add_argument("--full-test", action="store_true", help="Evaluate on full test split instead of test_clean_indices.json.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    label_map = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))
    names: list[str] = label_map["names"]
    neutral_id = int(label_map["label2id"]["neutral"])
    anger_id = int(label_map["label2id"]["anger"])
    clean_idx_path = out_dir / "test_clean_indices.json"
    clean_idx = None if args.full_test or not clean_idx_path.exists() else np.array(json.loads(clean_idx_path.read_text(encoding="utf-8")), dtype=np.int64)

    results: dict[str, dict[str, Any]] = {}
    stats_lines: list[str] = []

    for mode in ("raw", "harmonized"):
        x_tr, y_tr, x_te, y_te = load_mode(out_dir, mode)
        if clean_idx is not None:
            x_te, y_te = x_te[clean_idx], y_te[clean_idx]
        assert not np.isnan(x_tr).any() and not np.isinf(x_tr).any(), f"NaN/Inf in {mode} train"
        assert not np.isnan(x_te).any() and not np.isinf(x_te).any(), f"NaN/Inf in {mode} test"

        norms_tr = np.linalg.norm(x_tr, axis=1)
        cls_norms = {names[i]: f"{norms_tr[y_tr == i].mean():.2f}±{norms_tr[y_tr == i].std():.2f}" for i in range(len(names))}
        stats_lines.append(f"- **{mode}**: train `{x_tr.shape}`, test `{x_te.shape}`, NaN/Inf: `0`, train norm mean±std per class: {cls_norms}")

        x_tr_n = l2_normalize(x_tr)
        x_te_n = l2_normalize(x_te)

        lr = LogisticRegression(max_iter=1000, random_state=seed)
        lr.fit(x_tr_n, y_tr)
        lr_pred = lr.predict(x_te_n)

        knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
        knn.fit(x_tr_n, y_tr)
        knn_pred = knn.predict(x_te_n)

        results[mode] = {
            "logreg": eval_classifier(y_te, lr_pred, names, neutral_id),
            "knn5": eval_classifier(y_te, knn_pred, names, neutral_id),
        }
        print(
            f"[{mode}] LogReg acc={results[mode]['logreg']['accuracy']:.4f}, F1={results[mode]['logreg']['macro_f1']:.4f}, "
            f"neu_rec={results[mode]['logreg']['neutral_recall']:.4f} | "
            f"kNN-5 acc={results[mode]['knn5']['accuracy']:.4f}, F1={results[mode]['knn5']['macro_f1']:.4f}"
        )

    # Harmonized-only analyses: nearest-train cosine sim, t-SNE, 5-fold CV label noise
    x_tr, y_tr, x_te, y_te = load_mode(out_dir, "harmonized")
    x_tr_n = l2_normalize(x_tr)
    x_te_n = l2_normalize(x_te)

    # 3) Nearest train embedding cosine similarity for each test embedding
    best_sims = np.empty(len(x_te_n), dtype=np.float32)
    best_tr_idx = np.empty(len(x_te_n), dtype=np.int64)
    for s in range(0, len(x_te_n), 512):
        e = min(s + 512, len(x_te_n))
        sims = x_te_n[s:e] @ x_tr_n.T
        idx = np.argmax(sims, axis=1)
        best_tr_idx[s:e] = idx
        best_sims[s:e] = sims[np.arange(e - s), idx]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(best_sims, bins=50, edgecolor="black", alpha=0.8)
    ax.set_xlabel("Max Cosine Similarity to Train Embedding")
    ax.set_ylabel("Test Sample Count")
    ax.set_title("Harmonized Test -> Nearest Train Cosine Similarity")
    plt.tight_layout()
    plt.savefig(out_dir / "nearest_train_cos_sim_hist.png", dpi=120)
    plt.close(fig)

    ds_dir = PROJECT_ROOT / cfg["dataset_path"]
    train_ds = RafDbArrowDataset(ds_dir, "train", out_dir / "label_map.json")
    test_ds = RafDbArrowDataset(ds_dir, "test", out_dir / "label_map.json")

    top24_te = np.argsort(-best_sims)[:24]
    fig, axes = plt.subplots(6, 8, figsize=(16, 13))
    for k, te_i in enumerate(top24_te):
        r, c = k // 4, (k % 4) * 2
        tr_i = int(best_tr_idx[te_i])
        axes[r, c].imshow(test_ds.get_pil(int(te_i)))
        axes[r, c].set_title(f"te#{te_i} {names[int(y_te[te_i])]}\ncos={best_sims[te_i]:.4f}", fontsize=7)
        axes[r, c].axis("off")
        axes[r, c + 1].imshow(train_ds.get_pil(tr_i))
        axes[r, c + 1].set_title(f"tr#{tr_i} {names[int(y_tr[tr_i])]}\n", fontsize=7)
        axes[r, c + 1].axis("off")
    fig.suptitle("24 Most Similar Test / Train Pairs (Harmonized Embedding Cosine)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "nearest_train_24_pairs.png", dpi=120)
    plt.close(fig)

    # t-SNE on harmonized test embeddings
    tsne = TSNE(n_components=2, random_state=seed, init="pca", learning_rate="auto")
    coords = tsne.fit_transform(x_te_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(names):
        m = y_te == i
        ax.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.6, label=name)
    ax.legend(markerscale=2)
    ax.set_title("t-SNE of Harmonized Test Embeddings")
    plt.tight_layout()
    plt.savefig(out_dir / "tsne_harmonized.png", dpi=120)
    plt.close(fig)

    # 4) 5-fold CV logistic regression for label-noise candidates (prob < 0.1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = cross_val_predict(
        LogisticRegression(max_iter=1000, random_state=seed),
        x_tr_n,
        y_tr,
        cv=cv,
        method="predict_proba",
    )
    given_probs = probs[np.arange(len(y_tr)), y_tr]
    pred_cls = np.argmax(probs, axis=1)

    candidates = []
    for idx in np.where(given_probs < 0.1)[0]:
        candidates.append({
            "train_idx": int(idx),
            "given_label": names[int(y_tr[idx])],
            "pred_label": names[int(pred_cls[idx])],
            "given_prob": round(float(given_probs[idx]), 5),
            "pred_prob": round(float(probs[idx, pred_cls[idx]]), 5),
        })
    candidates.sort(key=lambda d: d["given_prob"])
    (out_dir / "label_noise_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    anger_cands = [c for c in candidates if c["given_label"] == "anger"]
    anger_show = anger_cands[:32]
    fig, axes = plt.subplots(4, 8, figsize=(16, 8.8))
    for ax, item in zip(axes.flat, anger_show):
        ax.imshow(train_ds.get_pil(item["train_idx"]))
        ax.set_title(f"#{item['train_idx']} p={item['given_prob']:.3f}\npred:{item['pred_label']}", fontsize=7)
        ax.axis("off")
    for ax in axes.flat[len(anger_show):]:
        ax.axis("off")
    fig.suptitle(f"Anger Label-Noise Candidates (p_given < 0.1; showing {len(anger_show)}/{len(anger_cands)})", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / "anger_noise_candidates_4x8.png", dpi=120)
    plt.close(fig)

    # Build phase3_report.md
    lr_raw = results["raw"]["logreg"]
    lr_harm = results["harmonized"]["logreg"]
    knn_raw = results["raw"]["knn5"]
    knn_harm = results["harmonized"]["knn5"]

    acc_drop_lr = lr_raw["accuracy"] - lr_harm["accuracy"]
    neu_drop_lr = lr_raw["neutral_recall"] - lr_harm["neutral_recall"]
    acc_drop_knn = knn_raw["accuracy"] - knn_harm["accuracy"]
    neu_drop_knn = knn_raw["neutral_recall"] - knn_harm["neutral_recall"]

    cls_counts_noise = {n: sum(1 for c in candidates if c["given_label"] == n) for n in names}

    report = f"""# Phase 3 Embedding & Baseline Report

## 1. Embedding Verification
{chr(10).join(stats_lines)}

## 2. Baseline Results (Test Split, N=4,095)

| Mode | Model | Accuracy | Macro-F1 | Neutral Recall | Neutral-vs-Rest Acc |
|---|---|---:|---:|---:|---:|
| raw | LogisticRegression | {lr_raw['accuracy']:.4f} | {lr_raw['macro_f1']:.4f} | {lr_raw['neutral_recall']:.4f} | {lr_raw['neutral_vs_rest_acc']:.4f} |
| raw | kNN (cosine, k=5) | {knn_raw['accuracy']:.4f} | {knn_raw['macro_f1']:.4f} | {knn_raw['neutral_recall']:.4f} | {knn_raw['neutral_vs_rest_acc']:.4f} |
| harmonized | LogisticRegression | {lr_harm['accuracy']:.4f} | {lr_harm['macro_f1']:.4f} | {lr_harm['neutral_recall']:.4f} | {lr_harm['neutral_vs_rest_acc']:.4f} |
| harmonized | kNN (cosine, k=5) | {knn_harm['accuracy']:.4f} | {knn_harm['macro_f1']:.4f} | {knn_harm['neutral_recall']:.4f} | {knn_harm['neutral_vs_rest_acc']:.4f} |

### Per-Class Recall
- **raw / LogReg:** `{ {k: round(v, 4) for k, v in lr_raw['per_class_recall'].items()} }`
- **raw / kNN-5:** `{ {k: round(v, 4) for k, v in knn_raw['per_class_recall'].items()} }`
- **harmonized / LogReg:** `{ {k: round(v, 4) for k, v in lr_harm['per_class_recall'].items()} }`
- **harmonized / kNN-5:** `{ {k: round(v, 4) for k, v in knn_harm['per_class_recall'].items()} }`

### Confusion Matrices (rows=true, cols=pred: {names})
- **raw / LogReg:** `{lr_raw['confusion_matrix']}`
- **harmonized / LogReg:** `{lr_harm['confusion_matrix']}`
- **raw / kNN-5:** `{knn_raw['confusion_matrix']}`
- **harmonized / kNN-5:** `{knn_harm['confusion_matrix']}`

## 3. Answers to Diagnostic Questions
1. **Raw -> Harmonized drop (shortcut measurement):**
   - LogisticRegression: overall accuracy dropped by `{acc_drop_lr:+.4f}` ({lr_raw['accuracy']:.4f} -> {lr_harm['accuracy']:.4f}); `neutral` recall dropped by `{neu_drop_lr:+.4f}` ({lr_raw['neutral_recall']:.4f} -> {lr_harm['neutral_recall']:.4f}).
   - kNN-5: overall accuracy dropped by `{acc_drop_knn:+.4f}` ({knn_raw['accuracy']:.4f} -> {knn_harm['accuracy']:.4f}); `neutral` recall dropped by `{neu_drop_knn:+.4f}` ({knn_raw['neutral_recall']:.4f} -> {knn_harm['neutral_recall']:.4f}).
2. **Neutral-vs-rest accuracy:**
   - `raw`: LogReg `{lr_raw['neutral_vs_rest_acc']:.4f}`, kNN-5 `{knn_raw['neutral_vs_rest_acc']:.4f}`
   - `harmonized`: LogReg `{lr_harm['neutral_vs_rest_acc']:.4f}`, kNN-5 `{knn_harm['neutral_vs_rest_acc']:.4f}`
3. **Nearest train cosine similarity (harmonized test):**
   - Min: `{best_sims.min():.4f}`, Median: `{np.median(best_sims):.4f}`, P95: `{np.percentile(best_sims, 95):.4f}`, P99: `{np.percentile(best_sims, 99):.4f}`, Max: `{best_sims.max():.4f}`.
   - Pairs >= 0.90: `{int((best_sims >= 0.90).sum())}`, >= 0.95: `{int((best_sims >= 0.95).sum())}`.
   - Histogram: `outputs/nearest_train_cos_sim_hist.png`, top 24 pairs: `outputs/nearest_train_24_pairs.png`.
4. **Label-noise candidates (5-fold CV LogReg on harmonized train, `p_given < 0.1`):**
   - Total candidates: `{len(candidates)}` / `{len(y_tr)}` (`{len(candidates)/len(y_tr):.2%}`)
   - By given class: `{cls_counts_noise}`
   - Saved to `outputs/label_noise_candidates.json` and `outputs/anger_noise_candidates_4x8.png`.
   - t-SNE plot: `outputs/tsne_harmonized.png`.
"""
    (out_dir / "phase3_report.md").write_text(report, encoding="utf-8")
    print("Saved outputs/phase3_report.md")


if __name__ == "__main__":
    main()
