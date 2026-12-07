import json
from pathlib import Path
import sys
from typing import Callable

from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_transform
from src.embeddings import extract_split_embeddings
from src.model_loader import load_backbone


FER2013_TO_RAF = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "neutral": "neutral",
    "sad": "sadness",
    "surprise": "surprise",
}


class Fer2013FolderDataset(Dataset):
    """Folder dataset for FER 2013 mapped to outputs/label_map.json."""

    def __init__(self, split_dir: Path, label_map_path: Path, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
        label2id: dict[str, int] = label_map["label2id"]
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for folder in sorted(split_dir.iterdir()):
            if not folder.is_dir() or folder.name not in FER2013_TO_RAF:
                continue
            cls_id = label2id[FER2013_TO_RAF[folder.name]]
            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, cls_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def main() -> None:
    """Extract chunked DINOv3 embeddings for FER 2013 train and test splits."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(int(cfg["seed"]))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    fer_emb_dir = out_dir / "embeddings" / "fer2013"
    label_map_path = out_dir / "label_map.json"
    fer_root = PROJECT_ROOT / "FER 2013 data"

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
