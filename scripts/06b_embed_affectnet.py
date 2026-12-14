import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import AFFECTNET_TO_RAF, AffectNetYoloDataset
from src.data.preprocess import build_transform
from src.embeddings import extract_split_embeddings
from src.model_loader import load_backbone, load_fer_models


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _max_cos_sim(x_q: np.ndarray, x_r: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    out = np.empty(len(x_q), dtype=np.float32)
    for s in range(0, len(x_q), chunk_size):
        e = min(s + chunk_size, len(x_q))
        out[s:e] = np.max(x_q[s:e] @ x_r.T, axis=1)
    return out


def main() -> None:
    """Extract DINOv3 embeddings for AffectNet YOLO_format and flag test near-duplicates."""
    parser = argparse.ArgumentParser(description="Extract DINOv3 embeddings for AffectNet.")
    parser.add_argument("--mode", default="harmonized", choices=["harmonized", "aligned"])
    parser.add_argument("--use-finetuned", action="store_true", help="Extract using outputs/finetuned/best.pt backbone.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    cfg["preprocess_mode"] = args.mode
    torch.manual_seed(int(cfg["seed"]))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    aff_sub = "affectnet" if args.mode == "harmonized" else f"affectnet_{args.mode}"
    aff_emb_dir = out_dir / "embeddings" / aff_sub
    if args.use_finetuned:
        shutil.rmtree(aff_emb_dir / "chunks", ignore_errors=True)
    label_map_path = out_dir / "label_map.json"
    aff_root = PROJECT_ROOT / "data" / "YOLO_format"
    yolo_names = yaml.safe_load((aff_root / "data.yaml").read_text(encoding="utf-8"))["names"]

    transform = build_transform(cfg)
    model = load_fer_models(cfg, out_dir)[0] if args.use_finetuned else load_backbone(cfg)

    for split in ("train", "valid", "test"):
        ds = AffectNetYoloDataset(aff_root / split, yolo_names, label_map_path, transform=transform)
        emb, _, _ = extract_split_embeddings(
            model, ds, out_dir=aff_emb_dir, split=split, batch_size=int(cfg["batch_size"]), chunk_size=1000
        )
        print(f"[{aff_sub}/{split}] Merged shape={emb.shape}, dtype={emb.dtype}")

    if args.mode != "harmonized":
        return

    aff_tr = _l2n(np.load(aff_emb_dir / "train_embeddings.npy"))
    aff_te = _l2n(np.load(aff_emb_dir / "test_embeddings.npy"))
    raf_te = _l2n(np.load(out_dir / "embeddings/harmonized/test_embeddings.npy"))
    fer_te = _l2n(np.load(out_dir / "embeddings/fer2013/test_embeddings.npy"))

    thresh = 0.90
    d_aff = set(np.where(_max_cos_sim(aff_tr, aff_te) >= thresh)[0].tolist())
    d_raf = set(np.where(_max_cos_sim(aff_tr, raf_te) >= thresh)[0].tolist())
    d_fer = set(np.where(_max_cos_sim(aff_tr, fer_te) >= thresh)[0].tolist())
    drop_idx = sorted(d_aff | d_raf | d_fer)
    print(f"AffectNet train dups >= {thresh}: vs_aff_test={len(d_aff)}, vs_raf_test={len(d_raf)}, vs_fer_test={len(d_fer)} -> total drop={len(drop_idx)}/{len(aff_tr)}")
    (out_dir / "affectnet_dup_indices.json").write_text(json.dumps(drop_idx), encoding="utf-8")


if __name__ == "__main__":
    main()
