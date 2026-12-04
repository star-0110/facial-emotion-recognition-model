import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import RafDbArrowDataset

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_dhash(img_rgb: Image.Image) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale)."""
    gray = np.asarray(img_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
    diff = gray[:, 1:] > gray[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def hash_split(ds: RafDbArrowDataset) -> tuple[np.ndarray, np.ndarray]:
    """Return (orig_hashes, flip_hashes) as uint64 arrays."""
    orig, flip = [], []
    for idx in tqdm(range(len(ds)), desc=f"dHash {ds.split}"):
        raw_bytes, _ = ds.get_raw_bytes_and_label(idx)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        orig.append(compute_dhash(img))
        flip.append(compute_dhash(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    return np.array(orig, dtype=np.uint64), np.array(flip, dtype=np.uint64)


def main() -> None:
    """Count Hamming <= 0, 1, 2 near-duplicates and save 24 closest train/test pairs."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    ds_dir = PROJECT_ROOT / cfg["dataset_path"]
    label_map = out_dir / "label_map.json"

    train_ds = RafDbArrowDataset(ds_dir, "train", label_map)
    test_ds = RafDbArrowDataset(ds_dir, "test", label_map)

    tr_o, _ = hash_split(train_ds)
    te_o, te_f = hash_split(test_ds)
    _, tr_f = hash_split(train_ds) if False else (tr_o, None)
    # Recompute flip for train only (fast)
    tr_f_list = []
    for idx in range(len(train_ds)):
        raw_bytes, _ = train_ds.get_raw_bytes_and_label(idx)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        tr_f_list.append(compute_dhash(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    tr_f = np.array(tr_f_list, dtype=np.uint64)

    def count_within(h_a: np.ndarray, h_b: np.ndarray, same_split: bool, collect_top: int = 0):
        c0_s = c1_s = c2_s = 0
        a_b = h_a.view(np.uint8).reshape(len(h_a), 8)
        b_b = h_b.view(np.uint8).reshape(len(h_b), 8)
        best: list[tuple[int, int, int]] = []
        for start in range(0, len(h_a), 512):
            end = min(start + 512, len(h_a))
            d = _POPCOUNT_LUT[np.bitwise_xor(a_b[start:end, None, :], b_b[None, :, :])].sum(axis=2)
            if same_split:
                rows = np.arange(start, end)[:, None]
                cols = np.arange(len(h_b))[None, :]
                mask = cols > rows
                d = np.where(mask, d, 99)
            c0_s += int((d == 0).sum())
            c1_s += int((d <= 1).sum())
            c2_s += int((d <= 2).sum())
            if collect_top > 0:
                min_idx = np.argmin(d, axis=1)
                for r in range(end - start):
                    c = int(min_idx[r])
                    best.append((int(d[r, c]), start + r, c))
        if collect_top > 0:
            best.sort(key=lambda t: t[0])
            return (c0_s, c1_s, c2_s), best[:collect_top]
        return (c0_s, c1_s, c2_s), []

    tr_same_cnt, _ = count_within(tr_o, tr_o, same_split=True)
    tr_flip_cnt, _ = count_within(tr_o, tr_f, same_split=True)
    xt_same_cnt, top_same = count_within(tr_o, te_o, same_split=False, collect_top=24)
    xt_flip_cnt, top_flip = count_within(tr_o, te_f, same_split=False, collect_top=24)

    print(f"within_train same (H=0, <=1, <=2): {tr_same_cnt}")
    print(f"within_train flip (H=0, <=1, <=2): {tr_flip_cnt}")
    print(f"train_vs_test same (H=0, <=1, <=2): {xt_same_cnt}")
    print(f"train_vs_test flip (H=0, <=1, <=2): {xt_flip_cnt}")

    # Merge top 24 closest train-vs-test pairs across same and flip
    merged = [(d, tr_i, te_i, "same") for d, tr_i, te_i in top_same] + [
        (d, tr_i, te_i, "flip") for d, tr_i, te_i in top_flip
    ]
    merged.sort(key=lambda t: t[0])
    seen_pairs: set[tuple[int, int]] = set()
    top24 = []
    for d, tr_i, te_i, orient in merged:
        if (tr_i, te_i) not in seen_pairs:
            seen_pairs.add((tr_i, te_i))
            top24.append((d, tr_i, te_i, orient))
        if len(top24) == 24:
            break

    fig, axes = plt.subplots(6, 8, figsize=(16, 13))
    for k, (d, tr_i, te_i, orient) in enumerate(top24):
        r = k // 4
        c = (k % 4) * 2
        tr_img = train_ds.get_pil(tr_i)
        te_img = test_ds.get_pil(te_i)
        tr_lbl = train_ds.names[train_ds.get_raw_bytes_and_label(tr_i)[1]]
        te_lbl = test_ds.names[test_ds.get_raw_bytes_and_label(te_i)[1]]
        axes[r, c].imshow(tr_img)
        axes[r, c].set_title(f"tr#{tr_i} {tr_lbl}\nH={d} ({orient})", fontsize=7)
        axes[r, c].axis("off")
        axes[r, c + 1].imshow(te_img)
        axes[r, c + 1].set_title(f"te#{te_i} {te_lbl}\n", fontsize=7)
        axes[r, c + 1].axis("off")

    fig.suptitle("24 Closest Train vs Test Pairs (dHash Hamming)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "near_dup_24_pairs.png", dpi=120)
    plt.close(fig)
    print("Saved outputs/near_dup_24_pairs.png")


if __name__ == "__main__":
    main()
