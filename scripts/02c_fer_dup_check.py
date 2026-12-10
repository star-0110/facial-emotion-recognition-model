import json
from pathlib import Path
import sys

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def max_cos_sim(x_query: np.ndarray, x_ref: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    """Compute max cosine similarity of each query row to any reference row."""
    out = np.empty(len(x_query), dtype=np.float32)
    for s in range(0, len(x_query), chunk_size):
        e = min(s + chunk_size, len(x_query))
        out[s:e] = np.max(x_query[s:e] @ x_ref.T, axis=1)
    return out


def main() -> None:
    """Flag FER 2013 train embeddings with cosine >= 0.90 to FER test or RAF test."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]

    fer_tr = l2_normalize(np.load(out_dir / "embeddings/fer2013/train_embeddings.npy"))
    fer_te = l2_normalize(np.load(out_dir / "embeddings/fer2013/test_embeddings.npy"))
    raf_te = l2_normalize(np.load(out_dir / "embeddings/harmonized/test_embeddings.npy"))

    sim_fer_te = max_cos_sim(fer_tr, fer_te)
    sim_raf_te = max_cos_sim(fer_tr, raf_te)

    thresh = 0.90
    dup_fer_te = set(np.where(sim_fer_te >= thresh)[0].tolist())
    dup_raf_te = set(np.where(sim_raf_te >= thresh)[0].tolist())
    drop_indices = sorted(dup_fer_te | dup_raf_te)

    print(f"FER train vs FER test (cos >= {thresh}): {len(dup_fer_te)}")
    print(f"FER train vs RAF test (cos >= {thresh}): {len(dup_raf_te)}")
    print(f"Total unique FER train indices to drop: {len(drop_indices)} / {len(fer_tr)}")

    (out_dir / "fer_dup_indices.json").write_text(json.dumps(drop_indices), encoding="utf-8")
    print(f"Saved {out_dir / 'fer_dup_indices.json'}")


if __name__ == "__main__":
    main()
