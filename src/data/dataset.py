import bisect
import io
import json
from pathlib import Path
from typing import Callable

from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from torch.utils.data import Dataset


FER2013_TO_RAF = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "neutral": "neutral",
    "sad": "sadness",
    "surprise": "surprise",
}

AFFECTNET_TO_RAF = {
    "Anger": "anger",
    "Disgust": "disgust",
    "Fear": "fear",
    "Happy": "happiness",
    "Neutral": "neutral",
    "Sad": "sadness",
    "Surprise": "surprise",
}


class Fer2013FolderDataset(Dataset):
    """Folder dataset for FER 2013 mapped to outputs/label_map.json."""

    def __init__(self, split_dir: Path, label_map_path: Path, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        label_map = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
        label2id: dict[str, int] = label_map["label2id"]
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for folder in sorted(Path(split_dir).iterdir()):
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


class AffectNetYoloDataset(Dataset):
    """YOLO-format AffectNet dataset mapped to outputs/label_map.json (drops Contempt)."""

    def __init__(
        self,
        split_dir: Path,
        yolo_names: list[str],
        label_map_path: Path,
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        label_map = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
        label2id: dict[str, int] = label_map["label2id"]
        self.transform = transform
        self.samples: list[tuple[Path, int, tuple[float, float, float, float]]] = []

        img_dir = Path(split_dir) / "images"
        lbl_dir = Path(split_dir) / "labels"
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            parts = lines[0].split()
            cls_name = yolo_names[int(parts[0])]
            if cls_name not in AFFECTNET_TO_RAF:
                continue
            box = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            self.samples.append((img_path, label2id[AFFECTNET_TO_RAF[cls_name]], box))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label, (cx, cy, bw, bh) = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if bw < 0.95 or bh < 0.95:
            w, h = img.size
            x0 = max(0, int(round((cx - bw / 2.0) * w)))
            y0 = max(0, int(round((cy - bh / 2.0) * h)))
            x1 = min(w, int(round((cx + bw / 2.0) * w)))
            y1 = min(h, int(round((cy + bh / 2.0) * h)))
            if x1 > x0 and y1 > y0:
                img = img.crop((x0, y0, x1, y1))
        return self.transform(img), label


class RafDbArrowDataset(Dataset):
    """Memory-mapped PyArrow IPC dataset for RAF-DB with lazy image decoding."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        label_map_path: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.transform = transform

        label_map = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
        self.names: list[str] = label_map["names"]
        self.label2id: dict[str, int] = label_map["label2id"]

        split_dir = self.dataset_dir / split
        info = json.loads((split_dir / "dataset_info.json").read_text(encoding="utf-8"))
        raw_names: list[str] = info["features"]["label"]["names"]
        # Remap dataset integer labels to outputs/label_map.json order if they ever differ.
        self._id_remap = [self.label2id[name] for name in raw_names]

        state = json.loads((split_dir / "state.json").read_text(encoding="utf-8"))
        self._tables: list[pa.Table] = []
        self._cum_rows: list[int] = []
        total = 0
        for entry in state["_data_files"]:
            mmap = pa.memory_map(str(split_dir / entry["filename"]), "r")
            tbl = ipc.open_stream(mmap).read_all()
            self._tables.append(tbl)
            total += tbl.num_rows
            self._cum_rows.append(total)
        self._total = total

    def __len__(self) -> int:
        return self._total

    def _locate(self, idx: int) -> tuple[pa.Table, int]:
        if idx < 0:
            idx += self._total
        if idx < 0 or idx >= self._total:
            raise IndexError(f"Index {idx} out of range for split '{self.split}' ({self._total})")
        shard_idx = bisect.bisect_right(self._cum_rows, idx)
        prev_end = self._cum_rows[shard_idx - 1] if shard_idx > 0 else 0
        return self._tables[shard_idx], idx - prev_end

    def get_raw_bytes_and_label(self, idx: int) -> tuple[bytes, int]:
        """Return raw encoded image bytes and mapped label index without decoding."""
        tbl, row = self._locate(idx)
        img_bytes: bytes = tbl["image"][row].as_py()["bytes"]
        raw_label = int(tbl["label"][row].as_py())
        return img_bytes, self._id_remap[raw_label]

    def get_bbox(self, idx: int) -> list[float]:
        """Return the raw bbox list for a sample."""
        tbl, row = self._locate(idx)
        return tbl["bbox"][row].as_py()

    def get_pil(self, idx: int) -> Image.Image:
        """Lazily decode one sample to an RGB PIL Image."""
        img_bytes, _ = self.get_raw_bytes_and_label(idx)
        img = Image.open(io.BytesIO(img_bytes))
        return img.convert("RGB") if img.mode != "RGB" else img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        img_bytes, label = self.get_raw_bytes_and_label(idx)
        img = Image.open(io.BytesIO(img_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform is not None:
            return self.transform(img), label
        return img, label
