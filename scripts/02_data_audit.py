from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import RafDbArrowDataset
from src.data.preprocess import build_transform
from src.model_loader import load_backbone


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_dhash(img_rgb: Image.Image) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale) for an RGB image."""
    gray = np.asarray(img_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
    diff = gray[:, 1:] > gray[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def scan_split(ds: RafDbArrowDataset) -> dict[str, Any]:
    """Scan a split for corrupt files, sizes, SHA-256, dHash, and class counts."""
    corrupt: list[int] = []
    size_counts: Counter[tuple[int, int]] = Counter()
    non_100: list[tuple[int, int, tuple[int, int]]] = []
    class_counts: Counter[int] = Counter()
    sha_list: list[str] = []
    dhash_orig: list[int] = []
    dhash_flip: list[int] = []
    labels: list[int] = []

    for idx in tqdm(range(len(ds)), desc=f"Scanning {ds.split}"):
        raw_bytes, label = ds.get_raw_bytes_and_label(idx)
        labels.append(label)
        class_counts[label] += 1
        sha_list.append(hashlib.sha256(raw_bytes).hexdigest())
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img.load()
            size = img.size
            size_counts[size] += 1
            if size != (100, 100):
                non_100.append((idx, label, size))
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            dhash_orig.append(compute_dhash(rgb))
            dhash_flip.append(compute_dhash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        except Exception:
            corrupt.append(idx)
            dhash_orig.append(0)
            dhash_flip.append(0)

    return {
        "corrupt": corrupt,
        "size_counts": size_counts,
        "non_100": non_100,
        "class_counts": class_counts,
        "sha": sha_list,
        "dhash_orig": np.array(dhash_orig, dtype=np.uint64),
        "dhash_flip": np.array(dhash_flip, dtype=np.uint64),
        "labels": labels,
    }


def count_near_duplicates(
    h_a: np.ndarray,
    h_b: np.ndarray,
    h_b_flip: np.ndarray,
    same_split: bool,
    max_dist: int = 4,
    chunk_size: int = 512,
) -> tuple[int, int]:
    """Count near-duplicate pairs (Hamming <= max_dist) for same and flipped orientations."""
    n_a = len(h_a)
    same_pairs = 0
    flip_pairs = 0
    a_bytes = h_a.view(np.uint8).reshape(n_a, 8)
    b_bytes = h_b.view(np.uint8).reshape(len(h_b), 8)
    bf_bytes = h_b_flip.view(np.uint8).reshape(len(h_b_flip), 8)

    for start in range(0, n_a, chunk_size):
        end = min(start + chunk_size, n_a)
        chunk = a_bytes[start:end, None, :]  # (C, 1, 8)
        d_same = _POPCOUNT_LUT[np.bitwise_xor(chunk, b_bytes[None, :, :])].sum(axis=2)
        d_flip = _POPCOUNT_LUT[np.bitwise_xor(chunk, bf_bytes[None, :, :])].sum(axis=2)
        if same_split:
            rows = np.arange(start, end)[:, None]
            cols = np.arange(len(h_b))[None, :]
            mask = cols > rows
            same_pairs += int(((d_same <= max_dist) & mask).sum())
            flip_pairs += int(((d_flip <= max_dist) & mask).sum())
        else:
            same_pairs += int((d_same <= max_dist).sum())
            flip_pairs += int((d_flip <= max_dist).sum())

    return same_pairs, flip_pairs


def save_image_grid(
    items: list[tuple[Image.Image, str]],
    rows: int,
    cols: int,
    out_path: Path,
    title: str,
) -> None:
    """Save a grid of PIL images with short captions."""
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.2))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, item in zip(axes_flat, items):
        img, caption = item
        ax.imshow(img)
        ax.set_title(caption, fontsize=7)
        ax.axis("off")
    for ax in axes_flat[len(items):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Run full Phase 2 data quality audit and model-batch acceptance check."""
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    rng = random.Random(seed)

    outputs_dir = PROJECT_ROOT / config["outputs_dir"]
    outputs_dir.mkdir(parents=True, exist_ok=True)
    label_map_path = outputs_dir / "label_map.json"
    dataset_dir = PROJECT_ROOT / config["dataset_path"]

    train_ds = RafDbArrowDataset(dataset_dir, "train", label_map_path)
    test_ds = RafDbArrowDataset(dataset_dir, "test", label_map_path)
    names = train_ds.names

    # 1. Check test bbox uniqueness in one line
    test_bboxes = {
        tuple(round(v, 4) for v in b)
        for tbl in test_ds._tables
        for b in tbl["bbox"].to_pylist()
    }
    print(f"Test split unique bboxes ({len(test_bboxes)}): {sorted(test_bboxes)}")

    # 2. Scan both splits
    tr = scan_split(train_ds)
    te = scan_split(test_ds)
    print(f"Corrupt images -> train: {len(tr['corrupt'])}, test: {len(te['corrupt'])}")
    print(f"Train image sizes: {dict(tr['size_counts'])}")
    print(f"Test image sizes:  {dict(te['size_counts'])}")

    # Non-100x100 breakdown by class
    for split_name, info in [("train", tr), ("test", te)]:
        by_cls = Counter(names[lbl] for _, lbl, _ in info["non_100"])
        print(f"{split_name} non-100x100 count={len(info['non_100'])}, classes={dict(by_cls)}")

    # 3. Exact duplicates (SHA-256)
    seen_train: dict[str, int] = {}
    within_train_dups: list[dict[str, Any]] = []
    for idx, h in enumerate(tr["sha"]):
        if h in seen_train:
            within_train_dups.append({"dup_idx": idx, "first_idx": seen_train[h], "sha256": h})
        else:
            seen_train[h] = idx

    test_hashes = defaultdict(list)
    for idx, h in enumerate(te["sha"]):
        test_hashes[h].append(idx)

    cross_dups: list[dict[str, Any]] = []
    cross_train_indices: set[int] = set()
    for idx, h in enumerate(tr["sha"]):
        if h in test_hashes:
            cross_dups.append({"train_idx": idx, "test_indices": test_hashes[h], "sha256": h})
            cross_train_indices.add(idx)

    dup_train_indices = {d["dup_idx"] for d in within_train_dups} | cross_train_indices
    dedup_train_indices = [i for i in range(len(train_ds)) if i not in dup_train_indices]

    # 4. Near-duplicates (dHash Hamming <= 4, original + flipped)
    tr_same, tr_flip = count_near_duplicates(tr["dhash_orig"], tr["dhash_orig"], tr["dhash_flip"], same_split=True)
    xt_same, xt_flip = count_near_duplicates(tr["dhash_orig"], te["dhash_orig"], te["dhash_flip"], same_split=False)
    print(f"Exact SHA-256 duplicates -> within_train: {len(within_train_dups)}, train_vs_test: {len(cross_dups)}")
    print(f"Train deduplicated count: {len(dedup_train_indices)} / {len(train_ds)}")
    print(f"Near-duplicates (dHash<=4) -> within_train(same={tr_same}, flip={tr_flip}), train_vs_test(same={xt_same}, flip={xt_flip})")

    (outputs_dir / "duplicates.json").write_text(
        json.dumps(
            {
                "within_train_exact": within_train_dups,
                "train_vs_test_exact": cross_dups,
                "near_duplicates_dhash_le_4": {
                    "within_train_same": tr_same,
                    "within_train_flip": tr_flip,
                    "train_vs_test_same": xt_same,
                    "train_vs_test_flip": xt_flip,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (outputs_dir / "train_dedup_indices.json").write_text(
        json.dumps(dedup_train_indices), encoding="utf-8"
    )

    # 5. Class distribution chart & class weights
    tr_counts = [tr["class_counts"][i] for i in range(len(names))]
    te_counts = [te["class_counts"][i] for i in range(len(names))]
    total_tr = sum(tr_counts)
    class_weights = {names[i]: round(total_tr / (len(names) * tr_counts[i]), 4) for i in range(len(names))}
    print("Balanced class weights (train):", class_weights)

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, tr_counts, width=0.4, label="train")
    ax.bar(x + 0.2, te_counts, width=0.4, label="test")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Count")
    ax.set_title("RAF-DB Class Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(outputs_dir / "class_distribution.png", dpi=120)
    plt.close(fig)

    # 6. Grids: 7x8 sample grid, non-100x100 grid, anger 4x8, neutral 4x8
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(tr["labels"]):
        by_class[lbl].append(idx)

    items_7x8 = []
    for cls_idx, cls_name in enumerate(names):
        picks = rng.sample(by_class[cls_idx], min(8, len(by_class[cls_idx])))
        for idx in picks:
            items_7x8.append((train_ds.get_pil(idx), f"{cls_name} #{idx}"))
    save_image_grid(items_7x8, 7, 8, outputs_dir / "sample_grid_7x8.png", "RAF-DB Train Samples (7x8)")

    non_100_items = []
    for split_name, ds, info in [("tr", train_ds, tr), ("te", test_ds, te)]:
        for idx, lbl, sz in info["non_100"]:
            non_100_items.append((ds.get_pil(idx), f"{split_name} #{idx} {names[lbl]}\n{sz[0]}x{sz[1]}"))
    if non_100_items:
        sample_non = non_100_items[:32]
        rows = (len(sample_non) + 7) // 8
        save_image_grid(sample_non, rows, 8, outputs_dir / "non_100x100_grid.png", f"Non-100x100 Samples (showing {len(sample_non)}/{len(non_100_items)})")

    anger_picks = rng.sample(by_class[train_ds.label2id["anger"]], 32)
    save_image_grid(
        [(train_ds.get_pil(i), f"anger #{i}") for i in anger_picks],
        4, 8, outputs_dir / "anger_samples_4x8.png", "Random Train Anger Samples (4x8)",
    )
    neutral_picks = rng.sample(by_class[train_ds.label2id["neutral"]], 32)
    save_image_grid(
        [(train_ds.get_pil(i), f"neutral #{i}") for i in neutral_picks],
        4, 8, outputs_dir / "neutral_samples_4x8.png", "Random Train Neutral Samples (4x8)",
    )

    # 7. Acceptance test: 1 batch through preprocess -> DataLoader -> backbone
    transform = build_transform(config)
    ds_tensor = RafDbArrowDataset(dataset_dir, "train", label_map_path, transform=transform)
    loader = DataLoader(ds_tensor, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0)
    batch_x, batch_y = next(iter(loader))
    print(
        f"Batch tensor: shape={tuple(batch_x.shape)}, dtype={batch_x.dtype}, "
        f"min={batch_x.min():.3f}, max={batch_x.max():.3f}, mean={batch_x.mean():.3f}, std={batch_x.std():.3f}"
    )
    model = load_backbone(config)
    device = next(model.parameters()).device
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            emb = model(batch_x.to(device))
    assert emb.shape == (batch_x.shape[0], 1024), f"Unexpected shape {emb.shape}"
    assert not torch.isnan(emb).any(), "NaN in batch embeddings"
    print(f"Backbone batch output: shape={tuple(emb.shape)}, dtype={emb.dtype}, labels_shape={tuple(batch_y.shape)}")


if __name__ == "__main__":
    main()
