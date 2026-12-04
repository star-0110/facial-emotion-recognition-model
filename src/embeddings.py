import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def _is_valid_chunk(path: Path, expected_len: int, embed_dim: int = 1024) -> bool:
    """Return True if a saved chunk .npz exists, loads cleanly, and matches expected shapes."""
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            emb = data["embeddings"]
            lbl = data["labels"]
            idx = data["indices"]
            return (
                emb.shape == (expected_len, embed_dim)
                and lbl.shape == (expected_len,)
                and idx.shape == (expected_len,)
                and not np.isnan(emb).any()
            )
    except Exception:
        return False


def _run_batch_with_oom_retry(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Run forward pass with fp16 CUDA autocast, halving sub-batch size on CUDA OOM."""
    bs = x.shape[0]
    cur_bs = bs
    while True:
        try:
            parts: list[np.ndarray] = []
            with torch.inference_mode():
                for s in range(0, bs, cur_bs):
                    sub = x[s : s + cur_bs].to(device, non_blocking=(device.type == "cuda"))
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        out = model(sub)
                    parts.append(out.float().cpu().numpy())
            return np.concatenate(parts, axis=0)
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"CUDA OOM; retrying with sub-batch size {cur_bs}")


def extract_split_embeddings(
    model: torch.nn.Module,
    dataset: Any,
    out_dir: Path,
    split: str,
    batch_size: int = 32,
    chunk_size: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract and save chunked embeddings for a split, resuming any finished chunks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    total = len(dataset)
    chunk_paths: list[Path] = []

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        expected_len = end - start
        chunk_path = chunks_dir / f"{split}_{start:06d}.npz"
        chunk_paths.append(chunk_path)

        if _is_valid_chunk(chunk_path, expected_len):
            print(f"[{split}] Skipping finished chunk {start}:{end}")
            continue

        subset = Subset(dataset, list(range(start, end)))
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

        emb_list: list[np.ndarray] = []
        lbl_list: list[np.ndarray] = []
        for batch_x, batch_y in tqdm(loader, desc=f"{split} {start}:{end}", leave=False):
            emb_list.append(_run_batch_with_oom_retry(model, batch_x, device))
            lbl_list.append(batch_y.numpy().astype(np.int64))

        emb_arr = np.concatenate(emb_list, axis=0).astype(np.float32)
        lbl_arr = np.concatenate(lbl_list, axis=0).astype(np.int64)
        idx_arr = np.arange(start, end, dtype=np.int64)

        tmp_path = chunks_dir / f"{split}_{start:06d}.tmp.npz"
        np.savez(tmp_path, embeddings=emb_arr, labels=lbl_arr, indices=idx_arr)
        os.replace(tmp_path, chunk_path)
        print(f"[{split}] Saved chunk {start}:{end} -> {chunk_path.name}")

    # Merge all chunks in order
    all_emb, all_lbl, all_idx = [], [], []
    for p in chunk_paths:
        with np.load(p) as data:
            all_emb.append(data["embeddings"])
            all_lbl.append(data["labels"])
            all_idx.append(data["indices"])

    emb_merged = np.concatenate(all_emb, axis=0).astype(np.float32)
    lbl_merged = np.concatenate(all_lbl, axis=0).astype(np.int64)
    idx_merged = np.concatenate(all_idx, axis=0).astype(np.int64)

    assert len(emb_merged) == total, f"Expected {total} rows, got {len(emb_merged)}"
    assert np.array_equal(idx_merged, np.arange(total, dtype=np.int64)), "Merged indices are not unique/complete"

    np.save(out_dir / f"{split}_embeddings.npy", emb_merged)
    np.save(out_dir / f"{split}_labels.npy", lbl_merged)
    np.save(out_dir / f"{split}_indices.npy", idx_merged)
    return emb_merged, lbl_merged, idx_merged


def config_hash(config: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 hash of the config dictionary."""
    raw = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]
