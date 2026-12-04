import bisect
import io
import json
from pathlib import Path
from typing import Any, Callable

from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from torch.utils.data import Dataset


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
