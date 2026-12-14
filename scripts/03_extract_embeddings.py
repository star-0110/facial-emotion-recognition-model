import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import RafDbArrowDataset
from src.data.preprocess import build_transform
from src.embeddings import config_hash, extract_split_embeddings
from src.model_loader import load_backbone, load_fer_models


def run_mode(mode: str, base_config: dict, use_finetuned: bool = False) -> None:
    """Extract train and test embeddings for one preprocess_mode."""
    cfg = dict(base_config)
    cfg["preprocess_mode"] = mode

    outputs_dir = PROJECT_ROOT / cfg["outputs_dir"]
    out_dir = outputs_dir / "embeddings" / mode
    if use_finetuned:
        shutil.rmtree(out_dir / "chunks", ignore_errors=True)
    label_map = outputs_dir / "label_map.json"
    ds_dir = PROJECT_ROOT / cfg["dataset_path"]

    transform = build_transform(cfg)
    model = load_fer_models(cfg, outputs_dir)[0] if use_finetuned else load_backbone(cfg)

    for split in ("train", "test"):
        ds = RafDbArrowDataset(ds_dir, split, label_map, transform=transform)
        emb, _, _ = extract_split_embeddings(
            model,
            ds,
            out_dir=out_dir,
            split=split,
            batch_size=int(cfg["batch_size"]),
            chunk_size=1000,
        )
        print(f"[{mode}/{split}] Merged shape={emb.shape}, dtype={emb.dtype}")

    meta = {
        "backbone": cfg["model_entry"],
        "weights_file": Path(cfg["weights_path"]).name,
        "preprocess_mode": mode,
        "harmonize_crop_fraction": float(cfg.get("harmonize_crop_fraction", 0.7593)),
        "image_size": int(cfg["image_size"]),
        "mean": cfg["mean"],
        "std": cfg["std"],
        "pooling": "x_norm_clstoken",
        "embed_dim": 1024,
        "finetuned": bool(use_finetuned),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash(cfg),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    """Run Phase 3 embedding extraction for raw and/or harmonized modes."""
    parser = argparse.ArgumentParser(description="Extract DINOv3 embeddings for RAF-DB.")
    parser.add_argument(
        "--mode",
        choices=["raw", "harmonized", "degraded", "tightface", "aligned", "both"],
        default="both",
    )
    parser.add_argument("--use-finetuned", action="store_true", help="Extract using outputs/finetuned/best.pt backbone.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    modes = ["raw", "harmonized"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(mode, cfg, use_finetuned=args.use_finetuned)


if __name__ == "__main__":
    main()
