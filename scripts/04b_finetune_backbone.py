import argparse
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import AffectNetYoloDataset, Fer2013FolderDataset, RafDbArrowDataset
from src.data.preprocess import build_train_transform, build_transform, detect_and_align_face
from src.model_loader import load_backbone, load_head, resolve_device


class CachedImageDataset(Dataset):
    """Lightweight picklable dataset reading pre-aligned 100x100 RGB PNG crops from disk."""

    def __init__(self, paths: list[Path], labels: list[int], transform: Any) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB")), self.labels[idx]


def _maybe_cache_aligned(
    ds: Any,
    indices: list[int],
    cache_dir: Path,
    crop_margin: float,
    crop_fraction: float,
    post_transform: Any,
) -> CachedImageDataset:
    """Cache YuNet 2-eye aligned 100x100 crops once to disk so epochs skip CPU face detection."""
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file():
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(records) == len(indices):
            return CachedImageDataset(
                [cache_dir / r["file"] for r in records],
                [int(r["label"]) for r in records],
                post_transform,
            )

    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_tf = ds.transform
    ds.transform = partial(detect_and_align_face, crop_margin=crop_margin, crop_fraction=crop_fraction)
    records = []
    try:
        for idx in tqdm(indices, desc=f"Caching {cache_dir.name}"):
            crop_img, lbl = ds[int(idx)]
            fname = f"{int(idx):06d}.png"
            crop_img.save(cache_dir / fname, format="PNG")
            records.append({"file": fname, "label": int(lbl)})
    finally:
        ds.transform = orig_tf
    manifest_path.write_text(json.dumps(records), encoding="utf-8")
    return CachedImageDataset(
        [cache_dir / r["file"] for r in records],
        [int(r["label"]) for r in records],
        post_transform,
    )


class WeightedFocalLoss(nn.Module):
    """Class-weighted Focal Loss with optional label smoothing."""

    def __init__(self, weight: torch.Tensor, gamma: float = 2.0, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def evaluate(
    backbone: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    device: torch.device,
    l2_norm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred)."""
    backbone.eval()
    head.eval()
    ys, preds = [], []
    with torch.inference_mode():
        for bx, by in loader:
            bx = bx.to(device, non_blocking=(device.type == "cuda"))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                emb = backbone(bx)
            emb = emb.float()
            if l2_norm:
                emb = F.normalize(emb, dim=1)
            pred = head(emb).argmax(dim=1).cpu().numpy()
            ys.append(by.numpy())
            preds.append(pred)
    return np.concatenate(ys), np.concatenate(preds)


def main() -> None:
    """Fine-tune ConvNeXt stages.2, stages.3, norm + MLP head on harmonized RAF-DB."""
    parser = argparse.ArgumentParser(description="Fine-tune last DINOv3 ConvNeXt stages.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--include-fer2013", action="store_true")
    parser.add_argument("--include-affectnet", action="store_true")
    parser.add_argument(
        "--aug-preset",
        choices=["baseline", "geom_photo", "domain", "full"],
        default="full",
        help="Train augmentation preset (see src.data.preprocess.build_train_transform).",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal loss gamma (0.0 = plain CrossEntropy).")
    parser.add_argument("--neutral-cap", type=int, default=0, help="Max neutral training samples (0 = no cap).")
    parser.add_argument(
        "--align-faces",
        action="store_true",
        help="Align faces with YuNet 2-eye similarity warp (cached once to disk) on train/val/test.",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: 2 on CUDA, 0 otherwise).")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    device_preview = resolve_device(cfg.get("device", "auto"))
    num_workers = args.num_workers if args.num_workers is not None else (2 if device_preview.type == "cuda" else 0)
    if device_preview.type == "cuda":
        torch.backends.cudnn.benchmark = True

    crop_margin = float(cfg.get("crop_margin", 0.10))
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    # When --align-faces is enabled, crops are pre-cached as 100x100 aligned PNGs so transforms skip YuNet per epoch.
    train_tf = build_train_transform(cfg, aug_preset=args.aug_preset, align_faces=False)
    eval_cfg = dict(cfg)
    if args.align_faces:
        eval_cfg["preprocess_mode"] = "raw"
    eval_tf = build_transform(eval_cfg)

    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    ft_dir = out_dir / "finetuned"
    ft_dir.mkdir(parents=True, exist_ok=True)
    label_map_path = out_dir / "label_map.json"
    label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    names: list[str] = label_map["names"]
    neutral_id = int(label_map["label2id"]["neutral"])

    splits = json.loads((out_dir / "head/split_indices.json").read_text(encoding="utf-8"))
    tr_idx = splits["train_indices"]
    va_idx = splits["val_indices"]
    te_clean_idx = json.loads((out_dir / "test_clean_indices.json").read_text(encoding="utf-8"))

    ds_dir = PROJECT_ROOT / cfg["dataset_path"]
    cache_root = out_dir / "aligned_cache"
    if args.align_faces:
        raf_tr_raw = RafDbArrowDataset(ds_dir, "train", label_map_path, transform=train_tf)
        raf_te_raw = RafDbArrowDataset(ds_dir, "test", label_map_path, transform=eval_tf)
        train_ds: Any = _maybe_cache_aligned(raf_tr_raw, tr_idx, cache_root / "raf_train", crop_margin, crop_fraction, train_tf)
        val_ds: Any = _maybe_cache_aligned(raf_tr_raw, va_idx, cache_root / "raf_val", crop_margin, crop_fraction, eval_tf)
        test_clean_ds: Any = _maybe_cache_aligned(raf_te_raw, te_clean_idx, cache_root / "raf_test_clean", crop_margin, crop_fraction, eval_tf)
    else:
        train_ds = Subset(RafDbArrowDataset(ds_dir, "train", label_map_path, transform=train_tf), tr_idx)
        val_ds = Subset(RafDbArrowDataset(ds_dir, "train", label_map_path, transform=eval_tf), va_idx)
        test_clean_ds = Subset(RafDbArrowDataset(ds_dir, "test", label_map_path, transform=eval_tf), te_clean_idx)

    y_tr_all = np.load(out_dir / "embeddings/harmonized/train_labels.npy")
    y_tr_sub = y_tr_all[np.array(tr_idx, dtype=np.int64)]

    if args.include_fer2013:
        fer_root = PROJECT_ROOT / "data/FER 2013 data/train"
        fer_tr_full = Fer2013FolderDataset(fer_root, label_map_path, transform=train_tf)
        fer_va_full = Fer2013FolderDataset(fer_root, label_map_path, transform=eval_tf)
        assert len(fer_tr_full) == 28709, f"Expected 28709 FER2013 train images, got {len(fer_tr_full)}"
        dup_set = set(json.loads((out_dir / "fer_dup_indices.json").read_text(encoding="utf-8")))
        fer_labels = np.array([lbl for _, lbl in fer_tr_full.samples], dtype=np.int64)
        fer_tr_idx, fer_va_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(fer_labels, fer_labels))
        fer_tr_clean = [int(i) for i in fer_tr_idx if int(i) not in dup_set]
        if args.align_faces:
            fer_tr_ds: Any = _maybe_cache_aligned(fer_tr_full, fer_tr_clean, cache_root / "fer_train", crop_margin, crop_fraction, train_tf)
            fer_va_ds: Any = _maybe_cache_aligned(fer_va_full, fer_va_idx.tolist(), cache_root / "fer_val", crop_margin, crop_fraction, eval_tf)
        else:
            fer_tr_ds = Subset(fer_tr_full, fer_tr_clean)
            fer_va_ds = Subset(fer_va_full, fer_va_idx.tolist())
        train_ds = ConcatDataset([train_ds, fer_tr_ds])
        val_ds = ConcatDataset([val_ds, fer_va_ds])
        y_tr_sub = np.concatenate([y_tr_sub, fer_labels[np.array(fer_tr_clean, dtype=np.int64)]], axis=0)

    if args.include_affectnet:
        aff_root = PROJECT_ROOT / "data/YOLO_format"
        yolo_names = yaml.safe_load((aff_root / "data.yaml").read_text(encoding="utf-8"))["names"]
        aff_tr_full = AffectNetYoloDataset(aff_root / "train", yolo_names, label_map_path, transform=train_tf)
        aff_dup = set(json.loads((out_dir / "affectnet_dup_indices.json").read_text(encoding="utf-8")))
        aff_keep = [i for i in range(len(aff_tr_full)) if i not in aff_dup]
        aff_labels = np.array([lbl for _, lbl, _ in aff_tr_full.samples], dtype=np.int64)
        if args.align_faces:
            aff_ds: Any = _maybe_cache_aligned(aff_tr_full, aff_keep, cache_root / "affectnet_train", crop_margin, crop_fraction, train_tf)
        else:
            aff_ds = Subset(aff_tr_full, aff_keep)
        train_ds = ConcatDataset([train_ds, aff_ds])
        y_tr_sub = np.concatenate([y_tr_sub, aff_labels[np.array(aff_keep, dtype=np.int64)]], axis=0)

    if args.neutral_cap > 0:
        neu_idx = np.where(y_tr_sub == neutral_id)[0]
        if len(neu_idx) > args.neutral_cap:
            rng = np.random.default_rng(seed)
            kept_neu = rng.choice(neu_idx, size=args.neutral_cap, replace=False)
            non_neu = np.where(y_tr_sub != neutral_id)[0]
            keep_idx = np.sort(np.concatenate([non_neu, kept_neu]))
            train_ds = Subset(train_ds, keep_idx.tolist())
            y_tr_sub = y_tr_sub[keep_idx]
            print(f"Undersampled neutral {len(neu_idx)} -> {args.neutral_cap} (train={len(train_ds)})")

    if args.include_fer2013 or args.include_affectnet:
        print(f"Combined training dataset -> train={len(train_ds)}, val={len(val_ds)}")

    loader_kw: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device_preview.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kw)
    va_loader = DataLoader(val_ds, batch_size=max(32, args.batch_size), shuffle=False, **loader_kw)
    te_loader = DataLoader(test_clean_ds, batch_size=max(32, args.batch_size), shuffle=False, **loader_kw)

    backbone = load_backbone(cfg)
    device = next(backbone.parameters()).device
    if device.type == "cpu":
        print("WARNING: No GPU (CUDA/MPS) detected; fine-tuning on CPU will be slow.")

    # Unfreeze last two ConvNeXt stages + final norm
    for name, p in backbone.named_parameters():
        if name.startswith("stages.2.") or name.startswith("stages.3.") or name.startswith("norm."):
            p.requires_grad_(True)

    head, head_meta = load_head(out_dir / "head/best.pt", device)
    for p in head.parameters():
        p.requires_grad_(True)
    l2_norm = bool(head_meta.get("l2_normalize", True))

    # Class weights (1/sqrt(count)) with configurable mild label smoothing
    counts = np.bincount(y_tr_sub, minlength=len(names))
    cw_np = 1.0 / np.sqrt(np.maximum(counts, 1))
    cw_np = cw_np / cw_np.mean()
    class_weights = torch.tensor(cw_np, dtype=torch.float32, device=device)
    if args.focal_gamma > 0:
        criterion: nn.Module = WeightedFocalLoss(
            weight=class_weights, gamma=args.focal_gamma, label_smoothing=args.label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    param_groups = [
        {"params": [p for n, p in backbone.named_parameters() if n.startswith("stages.2.")], "lr": 7e-6},
        {"params": [p for n, p in backbone.named_parameters() if n.startswith("stages.3.") or n.startswith("norm.")], "lr": 1e-5},
        {"params": list(head.parameters()), "lr": 3e-4},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_f1 = -1.0
    no_improve = 0
    last_ckpt = ft_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(str(last_ckpt), map_location=device, weights_only=False)
        backbone.load_state_dict(ck["backbone_state_dict"])
        head.load_state_dict(ck["head_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_f1 = float(ck["best_f1"])
        no_improve = int(ck["no_improve"])
        print(f"Resumed from epoch {start_epoch - 1} (best_f1={best_f1:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        backbone.train()
        head.train()
        total_loss = 0.0
        for bx, by in tqdm(tr_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            bx = bx.to(device, non_blocking=use_amp)
            by = by.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                emb = backbone(bx)
                emb_f = F.normalize(emb.float(), dim=1) if l2_norm else emb.float()
                loss = criterion(head(emb_f), by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * bx.size(0)

        scheduler.step()
        y_va, p_va = evaluate(backbone, head, va_loader, device, l2_norm=l2_norm)
        va_acc = float(accuracy_score(y_va, p_va))
        va_f1 = float(f1_score(y_va, p_va, average="macro", zero_division=0))
        if device.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        elif device.type == "mps":
            peak_gb = torch.mps.current_allocated_memory() / (1024 ** 3)
        else:
            peak_gb = 0.0
        print(f"Epoch {epoch}: loss={total_loss / len(train_ds):.4f}, val_acc={va_acc:.4f}, val_f1={va_f1:.4f}, peak_vram={peak_gb:.2f} GB")

        if va_f1 > best_f1:
            best_f1 = va_f1
            no_improve = 0
            torch.save(
                {
                    "arch": head_meta["arch"],
                    "in_dim": head_meta["in_dim"],
                    "hidden_dim": head_meta["hidden_dim"],
                    "dropout": float(head_meta.get("dropout", 0.3)),
                    "num_classes": head_meta["num_classes"],
                    "l2_normalize": l2_norm,
                    "class_names": names,
                    "epoch": epoch,
                    "val_macro_f1": round(best_f1, 4),
                    "aug_preset": args.aug_preset,
                    "label_smoothing": args.label_smoothing,
                    "preprocess_mode": eval_cfg.get("preprocess_mode", "harmonized"),
                    "backbone_state_dict": {k: v.cpu() for k, v in backbone.state_dict().items()},
                    "head_state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                },
                ft_dir / "best.pt",
            )
            print(f"  -> Saved new best checkpoint (val_f1={best_f1:.4f})")
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "best_f1": best_f1,
                "no_improve": no_improve,
                "backbone_state_dict": backbone.state_dict(),
                "head_state_dict": head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            last_ckpt,
        )
        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience})")
            break

    # Final evaluation on test_clean
    best_ck = torch.load(str(ft_dir / "best.pt"), map_location=device, weights_only=True)
    backbone.load_state_dict(best_ck["backbone_state_dict"])
    head.load_state_dict(best_ck["head_state_dict"])
    y_te, p_te = evaluate(backbone, head, te_loader, device, l2_norm=l2_norm)
    acc = float(accuracy_score(y_te, p_te))
    mf1 = float(f1_score(y_te, p_te, average="macro", zero_division=0))
    recs = recall_score(y_te, p_te, labels=list(range(len(names))), average=None, zero_division=0)
    print(f"test_clean (N={len(y_te)}): acc={acc:.4f}, macro_f1={mf1:.4f}")
    print("  per-class recall:", {names[i]: round(float(r), 4) for i, r in enumerate(recs)})
    m_no_neu = y_te != neutral_id
    non_neu_ids = [i for i in range(len(names)) if i != neutral_id]
    print(
        f"test_clean excl neutral (N={int(m_no_neu.sum())}): "
        f"acc={accuracy_score(y_te[m_no_neu], p_te[m_no_neu]):.4f}, "
        f"macro_f1={f1_score(y_te[m_no_neu], p_te[m_no_neu], labels=non_neu_ids, average='macro', zero_division=0):.4f}"
    )


if __name__ == "__main__":
    main()
