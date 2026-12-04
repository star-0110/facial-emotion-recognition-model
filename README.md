# Facial Emotion Recognition (DINOv3 ConvNeXt-Base + RAF-DB)

A facial expression recognition (FER) pipeline built on a frozen **DINOv3 ConvNeXt-Base** backbone (`1024`-dim embeddings) and the **RAF-DB 7-emotions** dataset (`anger`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, `surprise`).

This branch (`embedding-and-preproccessing`) contains the **preprocessing, data audit, and pre-extracted embeddings** so contributors can immediately train classifier heads and build the live webcam app **without needing the ~2 GB raw dataset**.

---

## Project Structure

```text
├── configs/
│   └── config.yaml                  # Paths, image size (224), normalization, class names, seed
├── data/
│   └── webcam_eval/<emotion>/       # Empty folders (keys 0–6) for your own webcam test captures
├── dinov3 source code/              # Official DINOv3 model code (read-only)
├── outputs/
│   ├── embeddings/
│   │   ├── harmonized/              # Primary 1024-dim embeddings (train: 16376x1024, test: 4095x1024)
│   │   ├── raw/                     # Unharmonized baseline embeddings
│   │   ├── degraded/                # Shortcut-probe embeddings (downscaled/blurred/JPEG hi-res)
│   │   └── tightface/               # Shortcut-probe embeddings (Haar face-cropped)
│   ├── label_map.json               # Canonical 0–6 label mapping shared across training & live app
│   ├── train_dedup_indices.json     # 16,374 deduplicated train indices (exact SHA-256 dups removed)
│   ├── test_clean_indices.json      # 3,625 clean test indices (nearest-train cosine < 0.90)
│   ├── duplicates.json              # Exact & near-duplicate audit results
│   ├── hard_examples.json           # 5-fold CV low-confidence train samples (for inspection only)
│   ├── harmonize_report.md          # Haar face-width measurement & crop fraction (0.7593)
│   ├── phase3_report.md             # Raw vs harmonized baseline metrics & diagnostic answers
│   └── *.png                        # Audit plots, sample grids, t-SNE, cosine similarity histogram
├── scripts/
│   ├── 01_check_model.py            # Verify DINOv3 weights, shapes, and fp32/fp16 timings
│   ├── 02_data_audit.py             # Image sizes, corrupt check, SHA-256/dHash dups, grids
│   ├── 02b_near_dup_check.py        # Strict dHash (Hamming 0/1/2) & 24 closest train/test pairs
│   ├── 03_extract_embeddings.py     # Chunked, resumable embedding extraction (--mode)
│   ├── 03b_eval_embeddings.py       # LogReg & cosine kNN baselines + leakage/t-SNE/CV analysis
│   ├── capture_webcam_eval.py       # Interactive OpenCV tool to capture labeled webcam frames (0–6)
│   └── eval_webcam.py               # Detect, harmonize, & embed data/webcam_eval/ (head placeholder)
├── src/
│   ├── data/
│   │   ├── dataset.py               # Memory-mapped PyArrow IPC lazy dataset reader
│   │   └── preprocess.py            # harmonize(), Haar face detector, and transform builders
│   ├── embeddings.py                # Chunked atomic .npz extraction & .npy merging
│   └── model_loader.py              # Load local DINOv3 ConvNeXt-Base + strict key verification
└── requirements.txt                 # Pinned Python 3.12 dependencies
```

---

## Setup

### 1. Environment (Python 3.12)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
> **Note:** `requirements.txt` pins `numpy==1.26.0`, `pyarrow==18.1.0`, `datasets==3.6.0`, and `opencv-python==4.11.0.86` for compatibility with `torch 2.6.0+cu124`.

### 2. Optional Assets (Ignored by Git due to size)
You **do not** need these to train classifier heads on the saved embeddings in `outputs/embeddings/harmonized/`. You only need them for live webcam inference or re-extracting embeddings:
- **Backbone weights (337.6 MB):** Place `dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth` in the project root (path configured in `configs/config.yaml`).
- **Raw dataset (~2 GB):** Place `raf-db-7emotions/` under `raf-db-7emotions-20261201T160646Z-1-001/raf-db-7emotions/` if you want to re-run `02_data_audit.py` or `03_extract_embeddings.py`.

---

## What's Already Done (Preprocessing & Embeddings)

1. **Data Audit & Harmonization (`src/data/preprocess.py`):**
   - All 6 non-neutral classes in this dataset are `100×100` tight face crops, whereas `neutral` images are hi-res (`≥268px`, mostly `512×512`) portraits.
   - Using OpenCV's Haar cascade on 300 samples per group, `harmonize()` center-crops hi-res images by **`0.7593`** and downsamples to `100×100` (`cv2.INTER_AREA`) before `Resize(224, BICUBIC) -> ToTensor -> ImageNet Normalize`.
2. **Pre-extracted Embeddings (`outputs/embeddings/harmonized/`):**
   - `train_embeddings.npy`: `(16376, 1024)` `float32` (`x_norm_clstoken`)
   - `test_embeddings.npy`: `(4095, 1024)` `float32`
3. **Baseline Results (`outputs/embeddings/harmonized/`):**
   - **Unweighted LogReg:** `0.8119` acc / `0.6867` macro-F1 on `test_clean` (`N=3,625`); `0.7551` acc / `0.6386` macro-F1 excluding `neutral` (`N=2,744`).
   - **Balanced LogReg (`class_weight="balanced"`):** `0.7895` acc / `0.6899` macro-F1 on `test_clean`; `0.7285` acc / `0.6438` macro-F1 excluding `neutral` (boosts `disgust` recall `0.19 → 0.56` and `fear` `0.42 → 0.71`).

---

## How to Continue From Here

### Step 1: Train a Classifier Head (No GPU/Raw Dataset Needed)
1. Load `outputs/embeddings/harmonized/train_embeddings.npy` and `train_labels.npy`.
2. Filter to `outputs/train_dedup_indices.json` (`16,374` unique samples), then carve a **stratified** train/validation split (e.g. `85/15`) for early stopping.
3. Train a linear probe and/or small MLP (`LayerNorm -> Linear -> GELU -> Dropout -> Linear`) with **class-weighted cross-entropy loss** to handle class imbalance (`fear`: 285 vs `happiness`: 4,755).
4. Evaluate on `outputs/test_clean_indices.json` (and the 6-class non-neutral subset) and save the best checkpoint to `outputs/head/best.pt`.

### Step 2: Test on Your Own Webcam Photos
1. Capture labeled frames (keys `0–6`, `X`/`Esc`/`q` to close):
   ```powershell
   .venv\Scripts\python.exe scripts\capture_webcam_eval.py
   ```
2. Load `outputs/head/best.pt` inside `scripts/eval_webcam.py` (where the placeholder is marked) to measure real-world webcam accuracy.

### Step 3: Build the Live Webcam App
- Reuse `detect_largest_face()`, `crop_with_margin(..., margin=0.10)`, and `harmonize()` from `src/data/preprocess.py`, plus `load_backbone()` from `src/model_loader.py` (with `torch.amp.autocast("cuda", dtype=torch.float16)` gated on CUDA) and your trained head.

---

## Known Dataset Caveats
- **Source shortcut on `neutral`:** Even after degradation (`0.9834`) and tight face cropping (`0.9895`), linear probes separate `neutral` from the other 6 classes at `>98%` due to dataset source differences. Always validate real `neutral` calibration on `data/webcam_eval/`.
- **Train/test leakage:** `470` test samples have cosine similarity `≥ 0.90` to a train sample. Use `outputs/test_clean_indices.json` (`N=3,625`) for honest evaluation.
- **Class imbalance:** `fear` (`285`) and `disgust` (`715`) are much smaller than `happiness` (`4,755`).
