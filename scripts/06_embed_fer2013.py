from pathlib import Path
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import FER2013_TO_RAF, Fer2013FolderDataset
from src.data.preprocess import build_transform
from src.embeddings import extract_split_embeddings
from src.model_loader import load_backbone


def main() -> None:
    """Extract chunked DINOv3 embeddings for FER 2013 train and test splits."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(int(cfg["seed"]))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    fer_emb_dir = out_dir / "embeddings" / "fer2013"
    label_map_path = out_dir / "label_map.json"
    fer_root = PROJECT_ROOT / "data" / "FER 2013 data"

    transform = build_transform(cfg)
    model = load_backbone(cfg)

    for split in ("train", "test"):
        ds = Fer2013FolderDataset(fer_root / split, label_map_path, transform=transform)
        emb, _, _ = extract_split_embeddings(
            model,
            ds,
            out_dir=fer_emb_dir,
            split=split,
            batch_size=int(cfg["batch_size"]),
            chunk_size=1000,
        )
        print(f"[fer2013/{split}] Merged shape={emb.shape}, dtype={emb.dtype}")


if __name__ == "__main__":
    main()
