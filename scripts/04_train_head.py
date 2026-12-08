import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import build_head, resolve_device


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def train_one_head(
    arch: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    class_weights: np.ndarray,
    device: torch.device,
    seed: int,
    max_epochs: int = 150,
    patience: int = 15,
) -> tuple[nn.Module, float, dict[str, Any]]:
    """Train a head with class-weighted CrossEntropyLoss and early stopping on val macro-F1."""
    torch.manual_seed(seed)
    model = build_head(arch).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
        num_workers=0,
    )
    x_va_t = torch.from_numpy(x_va).to(device)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            va_pred = model(x_va_t).argmax(dim=1).cpu().numpy()
        va_f1 = float(f1_score(y_va, va_pred, average="macro", zero_division=0))
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_f1, {"best_epoch": best_epoch, "val_macro_f1": round(best_f1, 4)}


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, label_ids: list[int], names: list[str]) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class recall, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))
    recs = recall_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "per_class_recall": {names[i]: round(float(r), 4) for i, r in zip(label_ids, recs)},
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    """Train linear probe and MLP head on harmonized (and optionally FER2013/AffectNet) embeddings."""
    parser = argparse.ArgumentParser(description="Train classifier heads on saved embeddings.")
    parser.add_argument("--mode", default="harmonized", help="Embeddings subfolder under outputs/embeddings/.")
    parser.add_argument("--include-fer2013", action="store_true", help="Include outputs/embeddings/fer2013/ in training.")
    parser.add_argument("--include-affectnet", action="store_true", help="Include outputs/embeddings/affectnet/ in training.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    head_dir = out_dir / "head"
    head_dir.mkdir(parents=True, exist_ok=True)

    label_map = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))
    names: list[str] = label_map["names"]
    neutral_id = int(label_map["label2id"]["neutral"])

    dedup_idx = np.array(json.loads((out_dir / "train_dedup_indices.json").read_text(encoding="utf-8")), dtype=np.int64)
    test_clean_idx = np.array(json.loads((out_dir / "test_clean_indices.json").read_text(encoding="utf-8")), dtype=np.int64)

    emb_dir = out_dir / "embeddings" / args.mode
    x_tr_all = l2_normalize(np.load(emb_dir / "train_embeddings.npy").astype(np.float32))
    y_tr_all = np.load(emb_dir / "train_labels.npy").astype(np.int64)
    x_te_all = l2_normalize(np.load(emb_dir / "test_embeddings.npy").astype(np.float32))
    y_te_all = np.load(emb_dir / "test_labels.npy").astype(np.int64)

    x_dedup = x_tr_all[dedup_idx]
    y_dedup = y_tr_all[dedup_idx]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_rel, va_rel = next(splitter.split(x_dedup, y_dedup))
    tr_indices = dedup_idx[tr_rel]
    va_indices = dedup_idx[va_rel]
    (head_dir / "split_indices.json").write_text(
        json.dumps({"train_indices": tr_indices.tolist(), "val_indices": va_indices.tolist()}),
        encoding="utf-8",
    )

    x_tr, y_tr = x_dedup[tr_rel], y_dedup[tr_rel]
    x_va, y_va = x_dedup[va_rel], y_dedup[va_rel]

    if args.include_fer2013:
        fer_dir = out_dir / "embeddings/fer2013"
        x_fer = l2_normalize(np.load(fer_dir / "train_embeddings.npy").astype(np.float32))
        y_fer = np.load(fer_dir / "train_labels.npy").astype(np.int64)
        fer_tr, fer_va = next(splitter.split(x_fer, y_fer))
        dup_path = out_dir / "fer_dup_indices.json"
        dup_set = set(json.loads(dup_path.read_text(encoding="utf-8"))) if dup_path.exists() else set()
        fer_tr_clean = np.array([int(i) for i in fer_tr if int(i) not in dup_set], dtype=np.int64)
        x_tr = np.concatenate([x_tr, x_fer[fer_tr_clean]], axis=0)
        y_tr = np.concatenate([y_tr, y_fer[fer_tr_clean]], axis=0)
        x_va = np.concatenate([x_va, x_fer[fer_va]], axis=0)
        y_va = np.concatenate([y_va, y_fer[fer_va]], axis=0)

    if args.include_affectnet:
        aff_dir = out_dir / "embeddings/affectnet"
        x_aff = l2_normalize(np.load(aff_dir / "train_embeddings.npy").astype(np.float32))
        y_aff = np.load(aff_dir / "train_labels.npy").astype(np.int64)
        aff_dup_path = out_dir / "affectnet_dup_indices.json"
        aff_dup = set(json.loads(aff_dup_path.read_text(encoding="utf-8"))) if aff_dup_path.exists() else set()
        aff_keep = np.array([i for i in range(len(x_aff)) if i not in aff_dup], dtype=np.int64)
        x_tr = np.concatenate([x_tr, x_aff[aff_keep]], axis=0)
        y_tr = np.concatenate([y_tr, y_aff[aff_keep]], axis=0)

    if args.include_fer2013 or args.include_affectnet:
        print(f"Combined embeddings -> train={len(x_tr)}, val={len(x_va)}")

    counts = np.bincount(y_tr, minlength=len(names))
    class_weights = (1.0 / np.sqrt(np.maximum(counts, 1))).astype(np.float32)
    class_weights = class_weights / class_weights.mean()

    device = resolve_device(cfg.get("device", "cuda"))
    print(f"Training on {device} | train={len(x_tr)}, val={len(x_va)}, test_clean={len(test_clean_idx)}")

    best_arch = ""
    best_model = None
    best_val_f1 = -1.0
    all_label_ids = list(range(len(names)))
    non_neu_ids = [i for i in all_label_ids if i != neutral_id]

    for arch in ("linear", "mlp"):
        model, val_f1, info = train_one_head(arch, x_tr, y_tr, x_va, y_va, class_weights, device, seed)
        with torch.inference_mode():
            te_pred = model(torch.from_numpy(x_te_all).to(device)).argmax(dim=1).cpu().numpy()

        res_clean = eval_predictions(y_te_all[test_clean_idx], te_pred[test_clean_idx], all_label_ids, names)
        no_neu_mask = y_te_all[test_clean_idx] != neutral_id
        res_no_neu = eval_predictions(
            y_te_all[test_clean_idx][no_neu_mask],
            te_pred[test_clean_idx][no_neu_mask],
            non_neu_ids,
            names,
        )
        print(
            f"[{arch}] val_f1={info['val_macro_f1']} (ep {info['best_epoch']}) | "
            f"test_clean acc={res_clean['accuracy']}, F1={res_clean['macro_f1']} | "
            f"excl_neutral acc={res_no_neu['accuracy']}, F1={res_no_neu['macro_f1']}"
        )
        print(f"  test_clean recall: {res_clean['per_class_recall']}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_arch = arch
            best_model = model

    assert best_model is not None
    ckpt = {
        "arch": best_arch,
        "in_dim": 1024,
        "hidden_dim": 256,
        "dropout": 0.3,
        "num_classes": len(names),
        "l2_normalize": True,
        "class_names": names,
        "preprocess_config": {
            "preprocess_mode": cfg.get("preprocess_mode", "harmonized"),
            "harmonize_crop_fraction": float(cfg.get("harmonize_crop_fraction", 0.7593)),
            "image_size": int(cfg["image_size"]),
            "mean": cfg["mean"],
            "std": cfg["std"],
        },
        "state_dict": {k: v.cpu() for k, v in best_model.state_dict().items()},
    }
    torch.save(ckpt, head_dir / "best.pt")
    (head_dir / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    print(f"Saved best head ({best_arch}, val_macro_f1={best_val_f1:.4f}) to {head_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
