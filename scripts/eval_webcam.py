import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, recall_score
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_raw_post_transform, crop_to_tensor, detect_faces_with_eyes
from src.model_loader import forward_logits_batch, get_logit_bias_vector, load_fer_models


def extract_logits_for_margin(
    samples: list[tuple[Path, int]],
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    post_transform,
    crop_fraction: float,
    crop_margin: float,
    batch_size: int,
    l2_norm: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Detect faces, crop with margin, and return (logits, labels, no_face_count)."""
    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    no_face_count = 0
    for img_path, cls_idx in samples:
        pil_img = Image.open(img_path).convert("RGB")
        detections = detect_faces_with_eyes(np.asarray(pil_img))
        if not detections:
            no_face_count += 1
            box, eyes = None, None
        else:
            box, eyes = max(detections, key=lambda d: d[0][2] * d[0][3])
        tensors.append(crop_to_tensor(pil_img, box, post_transform, crop_margin=crop_margin, crop_fraction=crop_fraction, eyes=eyes))
        labels.append(cls_idx)

    parts = [
        forward_logits_batch(backbone, head, torch.stack(tensors[s : s + batch_size]), l2_norm=l2_norm)
        for s in range(0, len(tensors), batch_size)
    ]
    return np.concatenate(parts, axis=0), np.array(labels, dtype=np.int64), no_face_count


def main() -> None:
    """Evaluate active FER model on data/webcam_eval/, with optional margin/offset sweeps."""
    parser = argparse.ArgumentParser(description="Evaluate FER model on data/webcam_eval/.")
    parser.add_argument("--sweep-margin", type=float, nargs="+", default=None)
    parser.add_argument("--sweep-offset", type=float, nargs="+", default=None)
    parser.add_argument("--dump-logits", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]
    eval_dir = PROJECT_ROOT / "data" / "webcam_eval"
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(cfg.get("crop_margin", 0.15))
    neu_id = names.index("neutral")
    logit_bias = get_logit_bias_vector(cfg, names)

    post_transform = build_raw_post_transform(cfg)

    samples: list[tuple[Path, int]] = []
    per_class_counts: dict[str, int] = {}
    for cls_idx, name in enumerate(names):
        folder = eval_dir / name
        imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if folder.exists() else []
        per_class_counts[name] = len(imgs)
        for p in imgs:
            samples.append((p, cls_idx))

    print("Per-class webcam_eval counts:", per_class_counts)
    if not samples:
        print("No images found in data/webcam_eval/. Capture images with scripts/capture_webcam_eval.py first.")
        return

    backbone, head, head_meta = load_fer_models(cfg, out_dir)
    l2_norm = bool(head_meta.get("l2_normalize", True))
    batch_size = int(cfg["batch_size"])

    if args.sweep_margin:
        print(f"\n=== Margin sweep (logit_bias={logit_bias.tolist()}) ===")
        for m in args.sweep_margin:
            logits, labels_arr, nf = extract_logits_for_margin(
                samples, backbone, head, post_transform, crop_fraction, m, batch_size, l2_norm
            )
            adj = logits + logit_bias[None, :]
            preds = adj.argmax(axis=1)
            acc = float((preds == labels_arr).mean())
            recs = recall_score(labels_arr, preds, labels=list(range(len(names))), average=None, zero_division=0)
            rec_d = {names[i]: round(float(r), 4) for i, r in enumerate(recs)}
            print(f"margin={m:.2f} | acc={acc:.4f} ({int((preds == labels_arr).sum())}/{len(labels_arr)}) | mean_neu_logit={logits[:, neu_id].mean():.2f} | no_face={nf} | recall={rec_d}")

    logits, labels_arr, no_face_count = extract_logits_for_margin(
        samples, backbone, head, post_transform, crop_fraction, crop_margin, batch_size, l2_norm
    )

    if args.sweep_offset:
        print(f"\n=== Offset sweep (margin={crop_margin}) ===")
        ang_id, sad_id = names.index("anger"), names.index("sadness")
        offs, accs, neu_recs, ang_recs, sad_recs = [], [], [], [], []
        for off in args.sweep_offset:
            adj = logits + logit_bias[None, :]
            adj[:, neu_id] = logits[:, neu_id] + off
            preds = adj.argmax(axis=1)
            acc = float((preds == labels_arr).mean())
            recs = recall_score(labels_arr, preds, labels=list(range(len(names))), average=None, zero_division=0)
            offs.append(off)
            accs.append(acc)
            neu_recs.append(float(recs[neu_id]))
            ang_recs.append(float(recs[ang_id]))
            sad_recs.append(float(recs[sad_id]))
            print(f"offset={off:6.1f} | acc={acc:.4f} | neu={recs[neu_id]:.4f}, ang={recs[ang_id]:.4f}, sad={recs[sad_id]:.4f}")

        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(offs, accs, marker="o", label="overall acc")
        ax.plot(offs, neu_recs, marker="s", label="neutral recall")
        ax.plot(offs, ang_recs, marker="^", label="anger recall")
        ax.plot(offs, sad_recs, marker="d", label="sadness recall")
        ax.set_xlabel("neutral_logit_offset")
        ax.set_ylabel("Score")
        ax.set_title(f"Offset Sweep on webcam_eval (margin={crop_margin})")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "phase2_offset_sweep.png", dpi=120)
        plt.close(fig)

    if args.dump_logits:
        args.dump_logits.parent.mkdir(parents=True, exist_ok=True)
        with args.dump_logits.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "true_label", "top1", "top1_logit", "top2", "top2_logit", "top3", "top3_logit"])
            for (img_path, true_idx), row_logits in zip(samples, logits):
                top3 = np.argsort(-row_logits)[:3]
                writer.writerow([
                    f"{img_path.parent.name}/{img_path.name}",
                    names[true_idx],
                    names[int(top3[0])], round(float(row_logits[top3[0]]), 3),
                    names[int(top3[1])], round(float(row_logits[top3[1]]), 3),
                    names[int(top3[2])], round(float(row_logits[top3[2]]), 3),
                ])
        print(f"Saved top-3 logits CSV to {args.dump_logits}")

    if not args.sweep_margin and not args.sweep_offset:
        print(f"Total images: {len(samples)}, frames with no face detected: {no_face_count}")
        adj = logits + logit_bias[None, :]
        probs = torch.softmax(torch.from_numpy(adj), dim=1).numpy()
        preds = probs.argmax(axis=1)
        acc = float((preds == labels_arr).mean())
        recs = recall_score(labels_arr, preds, labels=list(range(len(names))), average=None, zero_division=0)
        cm = confusion_matrix(labels_arr, preds, labels=list(range(len(names))))
        print(f"Webcam eval accuracy ({head_meta['arch']}, margin={crop_margin}, logit_bias={logit_bias.tolist()}): {acc:.4f} ({int((preds == labels_arr).sum())}/{len(labels_arr)})")
        print("Per-class recall:", {names[i]: round(float(r), 4) for i, r in enumerate(recs)})
        print(f"Confusion matrix (labels={names}):\n{cm}")


if __name__ == "__main__":
    main()
