import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util
_spec = importlib.util.spec_from_file_location("embed_fer2013", PROJECT_ROOT / "scripts/06_embed_fer2013.py")
_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_mod)
Fer2013FolderDataset = _mod.Fer2013FolderDataset
from src.data.dataset import RafDbArrowDataset
from src.data.preprocess import build_transform, harmonize
from src.model_loader import load_backbone, load_head


def build_train_transform(cfg: dict[str, Any]) -> transforms.Compose:
    """Build harmonized + train-time augmentation transform."""
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    size = int(cfg["image_size"])
    mean = tuple(float(v) for v in cfg["mean"])
    std = tuple(float(v) for v in cfg["std"])
    return transforms.Compose([
        transforms.Lambda(lambda img: harmonize(img, crop_fraction=crop_fraction)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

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
    train_ds: Any = Subset(RafDbArrowDataset(ds_dir, "train", label_map_path, transform=build_train_transform(cfg)), tr_idx)
    val_ds: Any = Subset(RafDbArrowDataset(ds_dir, "train", label_map_path, transform=build_transform(cfg)), va_idx)
    test_clean_ds = Subset(RafDbArrowDataset(ds_dir, "test", label_map_path, transform=build_transform(cfg)), te_clean_idx)

    y_tr_all = np.load(out_dir / "embeddings/harmonized/train_labels.npy")
    y_tr_sub = y_tr_all[np.array(tr_idx, dtype=np.int64)]

    if args.include_fer2013:
        fer_root = PROJECT_ROOT / "FER 2013 data/train"
        fer_tr_full = Fer2013FolderDataset(fer_root, label_map_path, transform=build_train_transform(cfg))
        fer_va_full = Fer2013FolderDataset(fer_root, label_map_path, transform=build_transform(cfg))
        fer_labels = np.array([lbl for _, lbl in fer_tr_full.samples], dtype=np.int64)
        fer_tr_idx, fer_va_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(fer_labels, fer_labels))
        train_ds = ConcatDataset([train_ds, Subset(fer_tr_full, fer_tr_idx.tolist())])
        val_ds = ConcatDataset([val_ds, Subset(fer_va_full, fer_va_idx.tolist())])
        y_tr_sub = np.concatenate([y_tr_sub, fer_labels[fer_tr_idx]], axis=0)
        print(f"Combined RAF-DB + FER2013 -> train={len(train_ds)}, val={len(val_ds)}")

    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    te_loader = DataLoader(test_clean_ds, batch_size=32, shuffle=False, num_workers=0)

    backbone = load_backbone(cfg)
    device = next(backbone.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Fine-tuning requires CUDA; run with .venv\\Scripts\\python.exe")

    # Unfreeze last two ConvNeXt stages + final norm
    for name, p in backbone.named_parameters():
        if name.startswith("stages.2.") or name.startswith("stages.3.") or name.startswith("norm."):
            p.requires_grad_(True)

    head, head_meta = load_head(out_dir / "head/best.pt", device)
    for p in head.parameters():
        p.requires_grad_(True)
    l2_norm = bool(head_meta.get("l2_normalize", True))

    # Class weights from training split
    counts = np.bincount(y_tr_sub, minlength=len(names))
    class_weights = torch.tensor(len(y_tr_sub) / (len(names) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    param_groups = [
        {"params": [p for n, p in backbone.named_parameters() if n.startswith("stages.2.")], "lr": 7e-6},
        {"params": [p for n, p in backbone.named_parameters() if n.startswith("stages.3.") or n.startswith("norm.")], "lr": 1e-5},
        {"params": list(head.parameters()), "lr": 3e-4},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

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
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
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
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Epoch {epoch}: loss={total_loss / len(train_ds):.4f}, val_acc={va_acc:.4f}, val_f1={va_f1:.4f}, peak_vram={peak_gb:.2f} GB")

        if va_f1 > best_f1:
            best_f1 = va_f1
            no_improve = 0
            torch.save(
                {
                    "arch": head_meta["arch"],
                    "in_dim": head_meta["in_dim"],
                    "hidden_dim": head_meta["hidden_dim"],
                    "num_classes": head_meta["num_classes"],
                    "l2_normalize": l2_norm,
                    "class_names": names,
                    "epoch": epoch,
                    "val_macro_f1": round(best_f1, 4),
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
