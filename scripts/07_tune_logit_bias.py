import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import ConcatDataset, DataLoader, Subset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import Fer2013FolderDataset, RafDbArrowDataset
from src.data.preprocess import build_transform
from src.model_loader import forward_logits_batch, load_fer_models


def main() -> None:
    """Tune per-class logit_bias via coordinate search on multi-person validation splits."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    label_map_path = out_dir / "label_map.json"
    names: list[str] = json.loads(label_map_path.read_text(encoding="utf-8"))["names"]
    val_tf = build_transform(cfg)

    splits = json.loads((out_dir / "head/split_indices.json").read_text(encoding="utf-8"))
    val_parts = [Subset(RafDbArrowDataset(PROJECT_ROOT / cfg["dataset_path"], "train", label_map_path, transform=val_tf), splits["val_indices"])]

    fer_root = PROJECT_ROOT / "data/FER 2013 data/train"
    if fer_root.exists():
        fer_va_full = Fer2013FolderDataset(fer_root, label_map_path, transform=val_tf)
        fer_labels = np.array([lbl for _, lbl in fer_va_full.samples], dtype=np.int64)
        _, fer_va_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=int(cfg["seed"])).split(fer_labels, fer_labels))
        val_parts.append(Subset(fer_va_full, fer_va_idx.tolist()))

    # Tune on curated RAF-DB val + FER 2013 val (avoid noisy AffectNet valid dominance)
    val_ds = ConcatDataset(val_parts) if len(val_parts) > 1 else val_parts[0]
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    bb, head, meta = load_fer_models(cfg, out_dir)
    l2_norm = bool(meta.get("l2_normalize", True))
    logits_list, labels_list = [], []
    for bx, by in loader:
        logits_list.append(forward_logits_batch(bb, head, bx, l2_norm=l2_norm))
        labels_list.append(by.numpy())
    logits = np.concatenate(logits_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0)

    bias = np.zeros(len(names), dtype=np.float32)
    base_f1 = float(f1_score(y_true, logits.argmax(axis=1), average="macro", zero_division=0))
    best_f1 = base_f1

    # Coordinate search over bounded bias grid [-1.25, 1.25]
    grid = np.linspace(-1.25, 1.25, 11)
    for _ in range(2):
        for c in range(len(names)):
            best_v = bias[c]
            for v in grid:
                cand = bias.copy()
                cand[c] = v
                f1 = float(f1_score(y_true, (logits + cand[None, :]).argmax(axis=1), average="macro", zero_division=0))
                if f1 > best_f1 + 1e-4:
                    best_f1 = f1
                    best_v = float(v)
            bias[c] = best_v

    bias = bias - float(np.median(bias))
    preds = (logits + bias[None, :]).argmax(axis=1)
    recs = recall_score(y_true, preds, labels=list(range(len(names))), average=None, zero_division=0)
    print(f"Multi-person val (N={len(y_true)}): base_f1={base_f1:.4f} -> tuned_f1={best_f1:.4f}, acc={accuracy_score(y_true, preds):.4f}")
    print("Per-class recall:", {names[i]: round(float(r), 4) for i, r in enumerate(recs)})
    print("\nRecommended logit_bias for configs/config.yaml:")
    print("logit_bias:")
    for name, v in zip(names, bias):
        print(f"  {name}: {round(float(v), 2)}")


if __name__ == "__main__":
    main()
