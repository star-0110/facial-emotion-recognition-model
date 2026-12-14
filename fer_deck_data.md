# FER Deck Data

## Repo Recon
- **R1:** 2-level repo tree (source: workspace filesystem, `README.md`):
  - `app/` — Live OpenCV webcam FER apps (`live_fer.py` DL, `live_fer_ml.py` ML/blended)
  - `configs/` — Shared pipeline YAML config (`config.yaml`)
  - `data/` — Raw datasets (`raf-db-7emotions`, `FER 2013 data`, `YOLO_format` AffectNet) & webcam holdouts (`webcam_eval`, `webcam_calib`)
  - `dinov3 source code/` — Official DINOv3 ConvNeXt model code (read-only)
  - `docs/` — Agent workflow, issue tracker, and Colab CLI docs (`docs/colab.md`, `docs/agents/`)
  - `models/` — OpenCV YuNet ONNX face + 5-landmark detector (`face_detection_yunet_2023mar.onnx`)
  - `outputs/` — Cached embeddings, checkpoints (`head/`, `finetuned/`), audit JSONs/PNGs, screenshots, and `outputs/ml/` reports/models
  - `scripts/` — Numbered DL pipeline scripts (`01`–`07`, `eval_webcam.py`, `capture_webcam_eval.py`) & ML CLIs (`ml_*.py`)
  - `src/` — Reusable DL (`data/`, `embeddings.py`, `model_loader.py`) and Classical ML (`src/ml/`) packages
  - `tests/` — Unit & integration tests (`test_pipeline.py`, `tests/ml/`)
- **R2:** **Facial Emotion Recognition (DINOv3 ConvNeXt-Base)** — A 7-class FER pipeline built on DINOv3 ConvNeXt-Base (`1024`-dim), trained jointly on RAF-DB and AffectNet with YuNet 2-eye alignment, Weighted Focal Loss, classical ML ensembles, and live OpenCV webcam apps (source: `README.md`).
- **R3:** Python `3.12.10`, `torch==2.6.0`, `torchvision==0.21.0`, `numpy==1.26.0`, `pillow==12.3.0`, `pyyaml==6.0.3`, `scikit-learn==1.9.1`, `tqdm==4.70.1`, `datasets==3.6.0`, `pyarrow==18.1.0`, `matplotlib==3.11.2`, `opencv-python==4.11.0.86`, `lightgbm>=4.5.0`, `xgboost>=2.1.0`, `imbalanced-learn>=0.12.0`, `joblib>=1.4.0`, `scipy>=1.13.0`, `pytest>=8.3.0` (source: `requirements.txt`, `requirements-ml.txt`, `outputs/phase0_report.md`).
- **R4:** Two tracks (source: `README.md`, `outputs/ml/benchmark_report.md`):
  - **Deep Learning track:** `scripts/01_check_model.py` -> `02_data_audit.py` -> `03_extract_embeddings.py` -> `04_train_head.py` -> `04b_finetune_backbone.py` -> `05_predict_image.py` / `app/live_fer.py`
  - **Classical ML track:** `scripts/ml_baseline.py` -> `ml_benchmark.py` -> `ml_imbalance_study.py` -> `ml_train.py` -> `ml_report.py` -> `ml_predict_image.py` / `app/live_fer_ml.py`
- **R5:** Two final models are reported side by side:
  - **DL Winner:** `outputs/finetuned/best.pt` (`val_f1=0.8359`, `test_clean` Acc `0.8883`, Macro-F1 `0.8143`) — highest `anger` (`0.8416`) and `sadness` (`0.8646`) recall (source: `README.md`).
  - **ML Winner:** `outputs/ml/best_ensemble.joblib` (`oof_stacking_ensemble` on fine-tuned aligned embeddings, `test_clean` Acc `0.8880` raw / `0.8869` postprocessed, Macro-F1 `0.8197` raw / `0.8168` postprocessed, `fear` recall `0.7385`) — highest overall `test_clean` Macro-F1 and `fear` recall (source: `README.md`, `outputs/ml/train_summary.json`, `outputs/ml/benchmark_report.md`).
- **R6:** Git log contributors (`git log --format="%an"`): `Manwelws` (20), `AbramMaged` (11), `Bahaa Ghonim` (3), `Gina George` (3), `Manwel Wasfy` (1), `Copilot` (1). *(NEEDS USER INPUT for official team names and roles.)*

---

## Slide 1 — Title & Team
- Q1.1: `Facial Emotion Recognition (DINOv3 ConvNeXt-Base)` (source: `README.md`)
- Q1.2: `NOT FOUND` — `NEEDS USER INPUT` for course / mini-project name, group codes, and faculty text.
- Q1.3: Git contributors: Manwel Wasfy (`Manwelws`), Abram Maged (`AbramMaged`), Bahaa Ghonim, Gina George — `NEEDS USER INPUT` for official full names and roles (source: `git log`).

## Slide 2 — Problem & Motivation
- Q2.1: Automated 7-class facial expression recognition bridging static curated benchmarks and live webcam inference, while overcoming severe class imbalance (`disgust`, `fear`) and dataset domain/resolution shortcuts (source: `README.md`, `outputs/phase3_report.md`).
- Q2.2: `NOT FOUND` in repo docs (`NEEDS USER INPUT` for target application domain; general HCI/affective computing in live webcam demo `app/live_fer.py`).
- Q2.3: Subtle unposed webcam expressions (`anger`, `sadness`, `fear`) lean toward `neutral`; RAF-DB `neutral` hi-res portrait shortcut; no subject-ID split available (source: `README.md`, `outputs/phase3_report.md`).
- Q2.4: `outputs/sample_grid_7x8.png` (7-emotion face grid) or `outputs/screenshots/fer_20261207_073249_038434.png` (live webcam overlay) (source: `outputs/`).

## Slide 3 — Objective & AI Approach
- Q3.1: Multi-class facial image classification across **7** emotion classes (source: `README.md`, `configs/config.yaml`).
- Q3.2: `0: anger`, `1: disgust`, `2: fear`, `3: happiness`, `4: neutral`, `5: sadness`, `6: surprise` (source: `outputs/label_map.json`, `configs/config.yaml`).
- Q3.3: **DINOv3 ConvNeXt-Base** (`dinov3_convnext_base`, LVD-1689M pretrained) with Stage-1 frozen MLP head and Stage-2 partial fine-tuning (`stages.2`, `stages.3`, `norm` + MLP head), plus Classical ML stacking (`shrinkage_lda`, `logistic_regression`, CUDA `xgboost`) on aligned embeddings (source: `README.md`, `scripts/04b_finetune_backbone.py`, `outputs/ml/train_summary.json`).
- Q3.4: 7-class Accuracy, Macro-F1, Excluding-Neutral Accuracy & Macro-F1, Per-Class Recall, Confusion Matrix, Log-Loss, ECE/MCE (source: `outputs/ml/train_summary.json`, `scripts/04b_finetune_backbone.py`).
- Q3.5: Predicted top emotion class + full 7-class softmax probability distribution (displayed as live probability bars) (source: `app/live_fer.py`, `scripts/05_predict_image.py`).

## Slide 4 — Dataset (source & labels)
- Q4.1: **RAF-DB** (`raf-db-7emotions`), **FER 2013** (`FER 2013 data`), **AffectNet YOLO** (`YOLO_format`, Contempt dropped); source URLs `NOT FOUND` in repo (note: `dataset_43602_croissant.json` is an unrelated OpenML FEER-Dataset metadata file) (source: `README.md`, `src/data/dataset.py`).
- Q4.2:
  - RAF-DB: `20,471` total (`train=16,376`, `test=4,095`) (source: `outputs/phase3_report.md`, `outputs/embeddings/harmonized/*_labels.npy`).
  - FER 2013: `28,709` train / `7,178` test (dropped in latest run due to noisy `fear` labels) (source: `README.md`, `scripts/04b_finetune_backbone.py`).
  - AffectNet YOLO: `2,423` test (train split size varies after deduplication; combined RAF-DB + AffectNet train = `27,598` before neutral cap, `23,615` after `--neutral-cap 1000`) (source: `README.md`, `outputs/embeddings/affectnet_aligned/`).
- Q4.3: RAF-DB: mostly `100×100` RGB face crops except hi-res `neutral` portraits (`≥268px`); FER 2013: `48×48` grayscale; AffectNet YOLO: variable-size RGB images with YOLO bounding boxes (source: `README.md`, `src/data/dataset.py`, `outputs/harmonize_report.md`).
- Q4.4: Mapped to canonical 0–6 `outputs/label_map.json` via `FER2013_TO_RAF` and `AFFECTNET_TO_RAF` (dropping AffectNet `Contempt`) (source: `src/data/dataset.py`).
- Q4.5: `NOT FOUND — verify at source` (source: `README.md`).
- Q4.6: RAF-DB: HuggingFace Arrow IPC (`load_from_disk` / `pyarrow.ipc`); FER 2013: class folders; AffectNet: YOLO `images/` + `labels/*.txt` (source: `src/data/dataset.py`).

## Slide 5 — Dataset Loading — Code
- Q5.1:
```python
DATASET_CONFIG = {
    "dataset_path": "data/raf-db-7emotions-20261201T160646Z-1-001/raf-db-7emotions",
    "affectnet_path": "data/YOLO_format",
    "image_size": 224,
    "seed": 42,
    "val_ratio": 0.15,
    "accepted_formats": [".jpg", ".jpeg", ".png", ".arrow"],
    "preprocess_mode": "aligned",
}
```
(source: `configs/config.yaml`, `src/data/dataset.py`, `scripts/04_train_head.py`)
- Q5.2:
```python
CLASS_NAMES = {
    0: "anger",
    1: "disgust",
    2: "fear",
    3: "happiness",
    4: "neutral",
    5: "sadness",
    6: "surprise",
}
```
(source: `outputs/label_map.json`)
- Q5.3:
  - **Loading:** Memory-mapped PyArrow IPC for RAF-DB (`RafDbArrowDataset`) and YOLO bbox cropping for AffectNet (`AffectNetYoloDataset`).
  - **Validation:** Verifies canonical `label_map.json` consistency and drops AffectNet `Contempt` class.
  - **Output:** Returns `(PIL.Image -> Tensor, int label_idx)` pairs ready for batching.
- Q5.4: `src/data/dataset.py` and `configs/config.yaml`.

## Slide 6 — Dataset Exploration (stats)
- Q6.1: `20,471` RAF-DB images | `7` emotion classes | `224×224` model input (`100×100` face crops) | `2` primary splits (`train` / `test`, with `15%` stratified `val`) (source: `outputs/phase3_report.md`, `configs/config.yaml`).
- Q6.2: RAF-DB raw counts (source: `outputs/embeddings/harmonized/train_labels.npy`, `test_labels.npy`):

| Emotion | Train (`16,376`) | Test (`4,095`) |
|---|---:|---:|
| `anger` (0) | `3,255` | `816` |
| `disgust` (1) | `715` | `162` |
| `fear` (2) | `285` | `70` |
| `happiness` (3) | `4,755` | `1,202` |
| `neutral` (4) | `4,139` | `993` |
| `sadness` (5) | `1,935` | `525` |
| `surprise` (6) | `1,292` | `327` |

- Q6.3: Largest train class `happiness` (`4,755`) vs smallest `fear` (`285`) — ratio **`16.68 : 1`** (source: `train_labels.npy`).
- Q6.4: `0` corrupt images (`NOT FOUND` explicit count >0; `scan_split` ran cleanly); `2` exact SHA-256 duplicates within train; `0` exact train/test duplicates; `4,743` near-duplicate train-vs-test pairs (`dHash <= 4`); RAF-DB `neutral` samples are hi-res portraits vs `100×100` crops; `687 / 16,376` (`4.20%`) label-noise candidates (`p_given < 0.1`) (source: `outputs/duplicates.json`, `outputs/phase3_report.md`).
- Q6.5: `scripts/02_data_audit.py` scanned all RAF-DB train/test shards for unreadable images, resolution mismatches, SHA-256 exact duplicates, dHash near-duplicates (same and flipped), class imbalance weights, and 5-fold CV label-noise candidates (source: `scripts/02_data_audit.py`, `outputs/phase3_report.md`).

## Slide 7 — Dataset Exploration — Code
- Q7.1:
```python
EXPLORATION_CONFIG = {
    "dhash_size": (9, 8),
    "near_dup_hamming_max": 4,
    "label_noise_cv_folds": 5,
    "label_noise_prob_thresh": 0.1,
    "batch_size": 32,
    "seed": 42,
}
```
(source: `scripts/02_data_audit.py`, `src/data/preprocess.py`)
- Q7.2:
  - **Image Validation:** Decodes raw Arrow bytes via PIL `img.load()`, logging corrupt indices and non-`100×100` sizes.
  - **Class Distribution:** Counts per-split labels and computes inverse-frequency weights.
  - **Pixel/Intensity Statistics:** Checks normalized tensor sanity (`test_pipeline.py`) and embedding L2 norms per class (`40.85–43.29`).
  - **Output:** Saves `outputs/duplicates.json`, `outputs/train_dedup_indices.json`, `outputs/class_distribution.png`, and `outputs/phase3_report.md`.

## Slide 8 — Dataset Visualization
- Q8.1 & Q8.2:
  - `outputs/class_distribution.png` — Train/test class counts showing severe `happiness`/`neutral` dominance over `fear`/`disgust` (source: `scripts/02_data_audit.py`).
  - `outputs/sample_grid_7x8.png` — 7×8 sample grid across all 7 emotions showing tight crops vs hi-res portraits (source: `scripts/02_data_audit.py`).
  - `outputs/non_100x100_grid.png` — Reveals non-`100×100` images are predominantly hi-res `neutral` portraits (source: `scripts/02_data_audit.py`, `README.md`).
  - `outputs/harmonize_grid.png` — Before/after `harmonize()` crop-and-downscale comparison removing the hi-res `neutral` shortcut (source: `outputs/harmonize_report.md`).
  - `outputs/tsne_harmonized.png` — 2D t-SNE of harmonized DINOv3 embeddings showing cluster separation and overlap on `fear`/`disgust` (source: `outputs/phase3_report.md`).
  - `outputs/nearest_train_cos_sim_hist.png` — Cosine similarity histogram of test vs nearest train (`470` pairs `>= 0.90`) (source: `outputs/phase3_report.md`).

## Slide 9 — Visualization — Code
- Q9.1:
```python
VISUALIZATION_CONFIG = {
    "grid_rows": 7,
    "samples_per_class": 8,
    "matplotlib_backend": "Agg",
    "dpi": 120,
    "seed": 42,
}
```
(source: `scripts/02_data_audit.py`, `scripts/eval_webcam.py`)
- Q9.2:
  - **Visualization Process:** Headless `matplotlib` (`Agg`) plots saved directly to `outputs/*.png` and `outputs/ml/figures/*.png`.
  - **Sample Selection:** Fixed seed (`42`) deterministic sampling per emotion class (`7×8` grid) and top cosine-similarity pairs.
  - **Output:** High-DPI PNG figures for class balance, harmonization, leakage pairs, and t-SNE.

## Slide 10 — Preprocessing (Part 1)
- Q10.1 **FILTER:** Check image decode integrity (`0` corrupt); filter non-7-class AffectNet `Contempt` labels; cap `neutral` training samples to `1,000` (`--neutral-cap 1000`) (source: `scripts/02_data_audit.py`, `src/data/dataset.py`, `scripts/04b_finetune_backbone.py`).
- Q10.2 **DUPLICATES:** SHA-256 exact hash (`2` within train dropped -> `16,374`); 64-bit dHash (`Hamming <= 4`); DINOv3 embedding cosine similarity `>= 0.90` (`470` RAF-DB test samples dropped -> `test_clean=3,625`; AffectNet & FER near-dups flagged in `*_dup_indices.json`) (source: `outputs/duplicates.json`, `outputs/phase3_report.md`, `scripts/06b_embed_affectnet.py`).
- Q10.3 **SPLIT:** Official `train`/`test` splits; `15%` `StratifiedShuffleSplit` (`seed=42`) on deduplicated train (`13,917` train / `2,457` val); 5-fold `StratifiedKFold` for ML CV (source: `scripts/04_train_head.py`, `src/ml/evaluation.py`).
- Q10.4 **LEAKAGE CONTROL:** Removed exact SHA-256 train duplicates and `>= 0.90` cosine train-test near-duplicates (`test_clean=3,625`); all ML scalers/PCA/samplers fit strictly inside CV folds. Limitation: no subject IDs in RAF-DB (source: `outputs/phase3_report.md`, `outputs/ml/benchmark_report.md`).

## Slide 11 — Preprocessing Part 1 — Code
- Q11.1:
```python
DUPLICATE_CONFIG = {
    "exact_hash": "sha256",
    "perceptual_hash": "dhash_64bit",
    "dhash_max_hamming": 4,
    "embedding_cos_thresh": 0.90,
    "train_dedup_file": "outputs/train_dedup_indices.json",
    "test_clean_file": "outputs/test_clean_indices.json",
}
```
(source: `scripts/02_data_audit.py`, `scripts/03b_eval_embeddings.py`, `scripts/06b_embed_affectnet.py`)
- Q11.2:
  - **Filtering:** Drops 2 exact train duplicates and AffectNet near-dups to test.
  - **Feature Extraction:** Extracts `1024`-dim L2-normalized DINOv3 embeddings for cosine similarity checks.
  - **Duplicate Detection:** Flags `>= 0.90` cosine similarity pairs across train and test splits.
  - **Leakage Check:** `src/ml/data.py` asserts zero row/index overlap between `train_dedup` and `test_clean`.
  - **Expected Output:** `16,374` deduplicated train indices and `3,625` clean test indices.
- Q11.3: `470 / 4,095` (`11.48%`) RAF-DB test images had nearest-train cosine `>= 0.90` and were excluded to form `test_clean` (`3,625`) (source: `outputs/phase3_report.md`).

## Slide 12 — Preprocessing (Part 2)
- Q12.1 **NORMALIZATION:** RGB conversion, `224×224` bicubic resize, ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`; compared `raw`, `harmonized` (center-crop `0.7593` + `INTER_AREA` `100×100`), `degraded`, `tightface`, and `aligned` (source: `configs/config.yaml`, `src/data/preprocess.py`).
- Q12.2 **AUGMENTATION (`domain` preset used in final run):** `degrade_hires` (`downscale_prob=0.35`, `min_scale=64`, `jpeg_prob=0.35`, `jpeg_quality=(40,85)`, `blur_prob=0.15` k=3, `grayscale_prob=0.20`, `noise_prob=0.25` std `3–8`), `RandomHorizontalFlip(0.5)`, `RandomAffine(10°, translate=0.06, scale=(0.9,1.1))`, `ColorJitter(0.25, 0.25, 0.2, 0.02)`, `RandomAutocontrast(0.2)`, `RandomAdjustSharpness(1.5, 0.2)` (source: `src/data/preprocess.py`).
- Q12.3 **FACE ALIGNMENT / CROPPING:** **OpenCV YuNet** (`face_detection_yunet_2023mar.onnx`) + `align_face_eyes()` 2-eye similarity warp (`dx=38.8`, `y=36.4` in `100×100`), fallback `crop_with_margin(0.10)` + `harmonize()`; pre-cached to `outputs/aligned_cache/` (source: `src/data/preprocess.py`, `scripts/04b_finetune_backbone.py`).
- Q12.4 **EXPORT / DATA PIPELINE:** Cached `100×100` PNG crops (`outputs/aligned_cache/`), `batch_size=32`, `num_workers=2` on CUDA (`0` on CPU/MPS), `pin_memory=True`, `persistent_workers=True` (source: `scripts/04b_finetune_backbone.py`).
- Q12.5 **VALIDATION:** 9 pipeline unit tests + 114 ML unit tests verify shapes, `NaN`-free tensors, label-map parity, and train/eval parity (`test_pipeline.py`, `tests/ml/`).

## Slide 13 — Preprocessing Part 2 — Code
- Q13.1:
```python
PREPROCESSING_CONFIG = {
    "preprocess_mode": "aligned",
    "detector": "YuNet (face_detection_yunet_2023mar.onnx)",
    "eye_align_size": 100,
    "image_size": 224,
    "aug_preset": "domain",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "seed": 42,
}
```
(source: `configs/config.yaml`, `src/data/preprocess.py`)
- Q13.2:
  1. **Splitting:** Deduplicated `RAF-DB` + `AffectNet`, stratified `85/15` train/val, `neutral` capped at `1,000`.
  2. **Normalization:** `224×224` bicubic resize + ImageNet mean/std.
  3. **Augmentation:** `domain` preset (webcam degradation + affine + color/contrast jitter).
  4. **Export:** Pre-aligned `100×100` PNG cache in `outputs/aligned_cache/` + `1024`-dim `.npy` embeddings.
  5. **Validation:** Unit-tested transform shapes, picklability, and train/serve alignment parity.

## Slide 14 — Model Development & Architecture
- Q14.1: **DINOv3 ConvNeXt-Base** (`dinov3_convnext_base`, weights `dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth`) (source: `configs/config.yaml`, `outputs/phase0_report.md`).
- Q14.2: Backbone: **`87,566,464`** params (`82,770,944` trainable in `stages.2`, `stages.3`, `norm`); MLP Head: **`266,247`** params; FLOPs: `NOT FOUND`; Input: `3×224×224`; Embedding dim: **`1024`** (source: `src/model_loader.py`, measured via `load_backbone`).
- Q14.3: Stage 1 froze all `87.57M` backbone params and trained only the MLP head; Stage 2 froze `downsample_layers` + `stages.0` + `stages.1` and fine-tuned `stages.2`, `stages.3`, `norm` + MLP head (`83.04M` total trainable) (source: `scripts/04b_finetune_backbone.py`).
- Q14.4: `LayerNorm(1024) -> Linear(1024, 256) -> GELU -> Dropout(0.3) -> Linear(256, 7)` on L2-normalized embeddings (source: `src/model_loader.py`).
- Q14.5: Untuned Logistic Regression (`0.6872` Macro-F1), Cosine kNN-5 (`0.5414`), and Stage-1 Frozen MLP Head (`0.7175`) (source: `outputs/phase3_report.md`, `outputs/ml/benchmark_report.md`).
- Q14.6: `NOT FOUND` (ASCII pipeline diagram only in `README.md:L7-L16`).
- Q14.7: **Classical ML Track:** `1024`-dim DINOv3 embeddings (raw / L2 / PCA-128 / SVD-128) with 9 classifiers (`shrinkage_lda`, `logistic_regression`, `calibrated_linear_svc`, `rbf_svm`, `cosine_knn`, `lightgbm`, `xgboost`, `extra_trees`, `random_forest`) + `OOFStackingEnsemble` (`shrinkage_lda_raw`, `logreg_l2_mixup`, CUDA `xgboost_l2_effnum` -> `LogisticRegression` meta-learner + `temperature+logit_bias`) (source: `src/ml/models.py`, `src/ml/ensembles.py`, `outputs/ml/train_summary.json`).

## Slide 15 — Model Training
- Q15.1: `WeightedFocalLoss(gamma=2.0, label_smoothing=0.05)` with `1/sqrt(count)` class weights; `AdamW` (`weight_decay=1e-2`); differential LR (`stages.2: 7e-6`, `stages.3/norm: 1e-5`, `head: 3e-4`); `CosineAnnealingLR` (source: `scripts/04b_finetune_backbone.py`).
- Q15.2: `max_epochs=5`, early stopping `patience=2` on `val_f1`, `batch_size=32`, `image_size=224`, CUDA `fp16` autocast + `GradScaler`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`5.61 GB` peak VRAM, `22m5s`) (source: `scripts/04b_finetune_backbone.py`, `outputs/phase0_report.md`).
- Q15.3: Best epoch **5/5**: `val_acc=0.9027`, `val_f1=0.8359` (source: `04b_finetune_backbone.py` run output).
- Q15.4: `1/sqrt(count)` class weights + `WeightedFocalLoss(gamma=2.0)` + `label_smoothing=0.05` + `--neutral-cap 1000` (`4,983 -> 1,000`) (source: `scripts/04b_finetune_backbone.py`).
- Q15.5: `NOT FOUND` (training curves are logged per epoch to stdout, not plotted to PNG).
- Q15.6: Epoch 5 train `loss=0.1237` (train acc not logged in `04b`); `val_acc=0.9027`, `val_f1=0.8359` (source: `04b_finetune_backbone.py` run output).

## Slide 16 — Baseline Training — Code
- Q16.1:
```python
BASELINE_TRAINING = {
    "framework": "PyTorch 2.6.0",
    "model": "dinov3_convnext_base",
    "pretrained_weights": "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
    "epochs": 5,
    "imgsz": 224,
    "batch": 32,
    "workers": 2,
    "optimizer": "AdamW (lr=7e-6 / 1e-5 / 3e-4)",
    "patience": 2,
    "device": "auto (cuda)",
    "seed": 42,
}
```
(source: `scripts/04b_finetune_backbone.py`, `configs/config.yaml`)
- Q16.2:
  - Saves best val Macro-F1 checkpoint to `outputs/finetuned/best.pt` and resumable state to `last.pt`.
  - Logs epoch loss, `val_acc`, `val_f1`, and `peak_vram` to console, then runs single `test_clean` evaluation.

## Slide 17 — Fine-Tuning & Hyperparameter Tuning
- Q17.1 & Q17.2: Key experiment progression (source: `README.md`, `outputs/phase3_report.md`, `outputs/ml/benchmark_report.md`, `04b` logs):

| Run / Experiment | What Changed | Epochs / CV | Val / OOF Macro-F1 | `test_clean` Macro-F1 |
|---|---|---|---:|---:|
| Baseline LogReg (`harmonized`) | Frozen embeddings, unweighted | — | `0.6748` (CV) | `0.6872` (full test) |
| Stage-1 MLP Head | Frozen embeddings, `LS=0.1` | early-stop | — | `0.7175` |
| Multi-Dataset ConvNeXt (v1) | `RAF+FER+AffectNet`, CE, unaligned | 4 | `0.7689` | `0.8476` |
| Aligned + `domain` aug | Dropped FER2013, `--align-faces` | 5 | `0.8401` | `0.8224` |
| **Aligned + Focal + Neutral Cap** | `gamma=2.0`, `--neutral-cap 1000` | 5 | **`0.8359`** | **`0.8143`** (`anger 0.842`, `sad 0.865`) |
| **ML Stacking (on above emb)** | `LDA+LogReg(Mixup)+XGB(CUDA)` | 5-fold CV | — | **`0.8197`** raw / **`0.8168`** post (`fear 0.739`) |

- Q17.3: Multiple settings changed between major stages (e.g., dropping FER2013 + adding `--align-faces`; then adding Focal Loss + `--neutral-cap 1000` together), while ML ablations (`benchmark_mode_ablation.json`, `benchmark_6family_pca_ablation.json`, `imbalance_study_harmonized.json`) varied one axis at a time (source: `outputs/ml/benchmark_report.md`).
- Q17.4: Latest Focal Loss + `--neutral-cap 1000` `outputs/finetuned/best.pt` (DL) and `outputs/ml/best_ensemble.joblib` (ML) were selected for aligning train/serve geometry and boosting `anger`, `sadness`, and `fear` recall without noisy FER 2013 labels (source: `README.md`, `outputs/ml/benchmark_report.md`).
- Q17.5: `outputs/ml/figures/ablation_curves.png` and `outputs/ml/figures/imbalance_comparison.png` (source: `outputs/ml/benchmark_report.md`).

## Slide 18 — Hyperparameter Experiments — Code
- Q18.1:
```python
HYPERPARAMETER_EXPERIMENTS = {
    "stage1_head": {"backbone": "frozen", "arch": "mlp", "lr": 1e-3, "label_smoothing": 0.1},
    "dl_aligned_ce": {"datasets": ["RAF", "AffectNet"], "align": True, "loss": "CE", "bs": 32},
    "dl_focal_cap": {"datasets": ["RAF", "AffectNet"], "align": True, "focal_gamma": 2.0, "neutral_cap": 1000},
    "ml_stacking": {"models": ["shrinkage_lda", "logreg_mixup", "xgboost_cuda"], "postprocess": "temp+logit_bias"},
}
```
(source: `scripts/04_train_head.py`, `scripts/04b_finetune_backbone.py`, `outputs/ml/train_summary.json`)
- Q18.2:
  - Compares frozen-embedding MLP vs partial ConvNeXt fine-tuning vs classical ML stacking.
  - Compares `CE` vs `WeightedFocalLoss(gamma=2.0)` + `neutral` undersampling (`1000`).
  - Evaluates 6 classical model families, 4 preprocessing modes, and 12+ imbalance strategies under 5-fold CV.

## Slide 19 — Model Testing & Evaluation
- Q19.1: Four headline metrics on held-out `RAF-DB test_clean` (`N=3,625`):
  - **DL (`outputs/finetuned/best.pt`):** Accuracy **`0.8883`**, Macro-F1 **`0.8143`**, Excl-Neutral Acc **`0.8546`**, Excl-Neutral Macro-F1 **`0.7863`** (macro-precision / weighted-F1 `NOT FOUND` in DL log) (source: `README.md`).
  - **ML (`oof_stacking_ensemble` raw / post):** Accuracy **`0.8880` / `0.8869`**, Macro-F1 **`0.8197` / `0.8168`**, Excl-Neutral Macro-F1 **`0.7928` / `0.7896`** (source: `outputs/ml/train_summary.json`).
- Q19.2: Per-class table on `test_clean` (`N=3,625`):
  - **DL (`best.pt`) Recall:** `anger 0.8416`, `disgust 0.6323`, `fear 0.6462`, `happiness 0.9219`, `neutral 0.9932`, `sadness 0.8646`, `surprise 0.8095` (P/F1 `NOT FOUND`) (source: `README.md`).
  - **ML (`oof_stacking_ensemble` postprocessed) P / R / F1** (computed from `outputs/ml/train_summary.json` confusion matrix):

| Emotion | Precision | Recall | F1 |
|---|---:|---:|---:|
| `anger` | `0.8228` | `0.8207` | `0.8218` |
| `disgust` | `0.5917` | `0.6452` | `0.6173` |
| `fear` | `0.6234` | `0.7385` | `0.6761` |
| `happiness` | `0.9506` | `0.9371` | `0.9438` |
| `neutral` | `0.9723` | `0.9966` | `0.9843` |
| `sadness` | `0.8775` | `0.8354` | `0.8559` |
| `surprise` | `0.8316` | `0.8061` | `0.8187` |

- Q19.3: `test_clean` has **`3,625`** images (`470` near-dups removed); strictly held out from all training, CV, and post-processing (`test_clean_eval_passes=1`) (source: `outputs/ml/train_summary.json`, `scripts/ml_train.py`).
- Q19.4: Comparison on `RAF-DB test_clean` (`N=3,625`) (source: `outputs/ml/benchmark_report.md`, `README.md`):

| Model | Acc | Macro-F1 | Disgust Recall | Fear Recall |
|---|---:|---:|---:|---:|
| Stage-1 PyTorch MLP (Frozen) | `0.8212` | `0.7175` | `0.3935` | `0.5077` |
| ML `shrinkage_lda_raw` (on fine-tuned aligned) | `0.8839` | `0.8120` | `0.5484` | `0.6923` |
| ML `oof_stacking_ensemble` (raw, fine-tuned aligned) | `0.8880` | **`0.8197`** | `0.6258` | `0.6923` |
| ML `oof_stacking_ensemble` (post, fine-tuned aligned) | `0.8869` | `0.8168` | **`0.6452`** | **`0.7385`** |
| **Stage-2 ConvNeXt (`best.pt`, Focal + Cap)** | **`0.8883`** | `0.8143` | `0.6323` | `0.6462` |

- Q19.5: `outputs/ml/figures/model_comparison.png`, `outputs/ml/figures/per_class_recall_heatmap.png`, `outputs/ml/figures/calibration_reliability.png` (source: `outputs/ml/benchmark_report.md`).

## Slide 20 — Testing & Prediction — Code
- Q20.1:
```python
TESTING_CONFIG = {
    "test_split": "test_clean (N=3625)",
    "single_pass_guard": True,
    "l2_normalize": True,
    "postprocess": "temperature+logit_bias",
    "device": "auto",
}
```
(source: `scripts/ml_train.py`, `src/model_loader.py`)
- Q20.2:
  - `EVALUATION_METRICS = ["accuracy", "macro_f1", "excl_neutral_accuracy", "excl_neutral_macro_f1", "per_class_recall", "confusion_matrix", "log_loss", "ece"]`
  - `TESTED_MODELS = ["shrinkage_lda_raw", "oof_stacking_ensemble", "stage2_convnext_mlp", "stage1_mlp_head"]` (source: `outputs/ml/train_summary.json`, `outputs/ml/benchmark_report.md`).
- Q20.3:
  - **Testing all models:** `SinglePassTestEvaluator` enforces exactly one evaluation pass on `test_clean`.
  - **Inference flow:** YuNet `detect_faces_with_eyes()` -> `align_face_eyes()` (`100×100`) -> `224×224` norm -> fine-tuned backbone -> head / ML ensemble -> softmax.
  - **Output directories:** `outputs/finetuned/`, `outputs/ml/`, `outputs/ml/figures/`.

## Slide 21 — Confusion Matrix & Error Analysis
- Q21.1: `outputs/ml/figures/confusion_matrix_ensemble.png` (and `confusion_matrix_standalone.png`); axes are **true = rows, predicted = columns** (`confusion_matrix(y_true, y_pred)` in `src/ml/evaluation.py`, `outputs/phase3_report.md`).
- Q21.2: Diagonal recalls (`oof_stacking_ensemble` postprocessed): `anger 0.8207`, `disgust 0.6452`, `fear 0.7385`, `happiness 0.9371`, `neutral 0.9966`, `sadness 0.8354`, `surprise 0.8061` (source: `outputs/ml/train_summary.json`).
- Q21.3: Top 3 confusion pairs (true -> predicted, from `outputs/ml/train_summary.json` CM):
  1. `sadness -> anger`: `42` samples (`8.75%`)
  2. `anger -> sadness`: `35` samples (`4.58%`)
  3. `disgust -> anger`: `33` samples (`21.29%`) (and `anger -> disgust`: `31`, `happiness -> anger`: `32`)
- Q21.4: Best class: **`neutral`** (`F1 = 0.9843`); Worst class: **`disgust`** (`F1 = 0.6173`) (source: `outputs/ml/train_summary.json`).
- Q21.5: Misclassified / hard-example galleries: `outputs/disgust_hard_examples_4x8.png`, `outputs/fear_hard_examples_4x8.png`, `outputs/anger_pred_neutral.png`, `outputs/anger_noise_candidates_4x8.png`. Written explanation: `fear` overlaps with `surprise` (`18` surprise->fear) and `disgust` overlaps with `anger` (`33` disgust->anger); subtle webcam expressions lean `neutral` without `webcam_calib` (source: `outputs/phase3_report.md`, `README.md`).

## Slide 22 — GUI / Application
- Q22.1: Desktop **OpenCV GUI** (`cv2.imshow`) in `app/live_fer.py` (DL) and `app/live_fer_ml.py` (ML / ML+DL blend) (source: `app/live_fer.py`, `app/live_fer_ml.py`).
- Q22.2: Live webcam stream (`0` via `CAP_DSHOW` on Windows / `CAP_AVFOUNDATION` on macOS); single-image CLI via `scripts/05_predict_image.py` & `scripts/ml_predict_image.py` (source: `src/data/preprocess.py`, `README.md`).
- Q22.3: Green face bounding box, top emotion label + confidence `%`, semi-transparent 7-class probability bar HUD, FPS counter, active mode label (`live_fer_ml.py`), screenshot saving (`s`) (source: `app/live_fer.py`, `app/live_fer_ml.py`).
- Q22.4: Keyboard controls: `s` save screenshot, `q` / `Esc` / window `X` quit; CLI flags on `live_fer_ml.py`: `--blend-dl`, `--ml-weight`, `--artifact`, `--camera-index`, `--logit-bias-json` (source: `app/live_fer.py`, `app/live_fer_ml.py`).
- Q22.5: `NOT FOUND` (no on-screen disclaimer text; macOS camera permission hint printed on open failure).
- Q22.6: `.venv\Scripts\python.exe app\live_fer.py` (DL) or `.venv\Scripts\python.exe app\live_fer_ml.py` (ML) (source: `README.md`).

## Slide 23 — GUI — Code
- Q23.1:
```python
APPLICATION_CONFIG = {
    "framework": "OpenCV (cv2) + PyTorch / scikit-learn",
    "dl_checkpoint": "outputs/finetuned/best.pt",
    "ml_artifact": "outputs/ml/best_ensemble.joblib",
    "input_type": "Live Webcam (LatestFrameReader thread)",
    "image_size": 224,
    "device": "auto (cuda/mps/cpu)",
    "ema_alpha": 0.4,
    "iou_thresh": 0.3,
}
```
(source: `app/live_fer.py`, `app/live_fer_ml.py`, `configs/config.yaml`)
- Q23.2: `APPLICATION_TABS = ["Live Webcam HUD"]` (single OpenCV window); `EMOTION_CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]` (source: `app/live_fer.py`).
- Q23.3:
  - Threaded `LatestFrameReader` avoids webcam buffer lag.
  - Greedy IoU face tracking (`update_tracks`) prevents label flickering across multiple faces.
  - Supports pure DL (`live_fer.py`), pure ML, or weighted ML+DL probability blending (`--blend-dl`).

## Slide 24 — Demo
- Q24.1: `outputs/screenshots/fer_20261207_073249_038434.png` (live webcam HUD screenshot) (source: `outputs/screenshots/`).
- Q24.2: Launch app -> `LatestFrameReader` grabs latest frame -> YuNet detects faces & eyes -> `align_face_eyes()` crops `100×100` -> `224×224` norm -> DINOv3 backbone + head/ML ensemble -> IoU EMA smoothing -> draw box, bars, FPS -> press `s` to save screenshot or `q`/`Esc` to quit (source: `app/live_fer.py`, `app/live_fer_ml.py`).
- Q24.3: `NOT FOUND` — `outputs/screenshots/` has 1 screenshot (`fer_20261207_073249_038434.png`, predicted `neutral 99.77%` via `ml_predict_image.py`); individual RAF-DB test images are packed inside PyArrow shards, not standalone files (source: `outputs/screenshots/`, `scripts/ml_predict_image.py`).

## Slide 25 — Output Samples
- Q25.1: `outputs/screenshots/fer_20261207_073249_038434.png` — `ml_predict_image.py` predicted `neutral (99.77%)` (`sadness: 0.001, surprise: 0.001`). Only 1 saved prediction screenshot exists in `outputs/screenshots/` (`NEEDS USER INPUT` / capture 3 more expressions via `s` key).
- Q25.2: Saved error/hard-example grids: `outputs/anger_pred_neutral.png` (true `anger` predicted `neutral`), `outputs/disgust_hard_examples_4x8.png`, `outputs/fear_hard_examples_4x8.png` (source: `outputs/`).

## Slide 26 — Conclusion & Q&A
- Q26.1: **DL:** `outputs/finetuned/best.pt` (`test_clean` Acc `0.8883`, Macro-F1 `0.8143`); **ML:** `outputs/ml/best_ensemble.joblib` (`test_clean` Acc `0.8880` raw / `0.8869` post, Macro-F1 `0.8197` raw / `0.8168` post, `fear` recall `0.7385`) (source: `README.md`, `outputs/ml/train_summary.json`).
- Q26.2: Strongest class: **`neutral`** (`F1 = 0.9843`, recall `0.9966` ML / `0.9932` DL); Weakest class: **`disgust`** (`F1 = 0.6173`, recall `0.6452` ML / `0.6323` DL) (source: `outputs/ml/train_summary.json`, `README.md`).
- Q26.3: Subtle unposed webcam `anger`/`sadness`/`fear` lean toward `neutral` when `logit_bias=0.0` and `data/webcam_calib/` is empty; RAF-DB `neutral` hi-res portrait domain gap; no subject-level split metadata (source: `README.md`, `outputs/phase3_report.md`).
- Q26.4: Capture multi-session `data/webcam_calib/` photos for in-domain calibration and re-run `scripts/eval_webcam.py` / `scripts/ml_eval_webcam.py` on the new checkpoints (source: `fix plan.md`, `README.md`).
- Q26.5: `NEEDS USER INPUT` (repo `git log` shows commits by `Manwelws`, `AbramMaged`, `Bahaa Ghonim`, `Gina George`, `Manwel Wasfy`, `Copilot`, without formal slide role assignments).

---

## Asset Checklist

| # | File path | What it shows | Best slide |
|---|---|---|---|
| 1 | `outputs/class_distribution.png` | RAF-DB train/test per-class sample counts | Slide 6, Slide 8 |
| 2 | `outputs/sample_grid_7x8.png` | 7×8 grid of sample faces across all 7 emotions | Slide 2, Slide 8 |
| 3 | `outputs/non_100x100_grid.png` | Hi-res non-100×100 images (mostly `neutral` portraits) | Slide 8, Slide 10 |
| 4 | `outputs/harmonize_grid.png` | Center-crop `0.7593` harmonization before/after comparison | Slide 8, Slide 12 |
| 5 | `outputs/phase1_bbox_grid.png` | Haar face bounding box detection examples | Slide 12 |
| 6 | `outputs/tsne_harmonized.png` | 2D t-SNE projection of harmonized DINOv3 embeddings | Slide 8, Slide 14 |
| 7 | `outputs/nearest_train_cos_sim_hist.png` | Test-to-nearest-train cosine similarity histogram | Slide 10, Slide 11 |
| 8 | `outputs/nearest_train_24_pairs.png` | Top 24 closest train/test near-duplicate pairs | Slide 10, Slide 11 |
| 9 | `outputs/ml/figures/model_comparison.png` | Classical ML vs DL baselines Macro-F1 bar chart | Slide 19 |
| 10 | `outputs/ml/figures/ablation_curves.png` | Preprocessing mode & PCA/SVD dimensionality ablation curves | Slide 17 |
| 11 | `outputs/ml/figures/imbalance_comparison.png` | Class-imbalance strategy comparison (weighting, SMOTE/ADASYN, postprocess) | Slide 17 |
| 12 | `outputs/ml/figures/confusion_matrix_ensemble.png` | Held-out `test_clean` confusion matrix (`oof_stacking_ensemble`) | Slide 21 |
| 13 | `outputs/ml/figures/confusion_matrix_standalone.png` | Held-out `test_clean` confusion matrix (`shrinkage_lda_raw`) | Slide 21 |
| 14 | `outputs/ml/figures/per_class_recall_heatmap.png` | Per-class recall heatmap highlighting `disgust` and `fear` | Slide 19, Slide 21 |
| 15 | `outputs/ml/figures/calibration_reliability.png` | Probability calibration reliability diagram (ECE/MCE) | Slide 19 |
| 16 | `outputs/anger_pred_neutral.png` | Error gallery: `anger` misclassified as `neutral` | Slide 21, Slide 25 |
| 17 | `outputs/disgust_hard_examples_4x8.png` | Hard/noisy `disgust` training examples | Slide 21, Slide 25 |
| 18 | `outputs/fear_hard_examples_4x8.png` | Hard/noisy `fear` training examples | Slide 21, Slide 25 |
| 19 | `outputs/screenshots/fer_20261207_073249_038434.png` | Live webcam GUI screenshot with face box & prob bars | Slide 22, Slide 24, Slide 25 |

---

## Not Found / Needs User Input
- Slide 1 (Q1.2, Q1.3) & Slide 26 (Q26.5) — `NEEDS USER INPUT` for official team names, roles, course/mini-project name, and faculty text.
- Slide 2 (Q2.2) — `NOT FOUND`: target application domain (HCI/education/driver monitoring) not explicitly specified in repo docs.
- Slide 4 (Q4.1, Q4.5) — `NOT FOUND`: original source URLs and dataset licenses for RAF-DB, FER 2013, and AffectNet (`dataset_43602_croissant.json` is an unrelated OpenML FEER-Dataset file).
- Slide 14 (Q14.2, Q14.6) — `NOT FOUND`: model FLOPs/GFLOPs and a visual architecture diagram image.
- Slide 15 (Q15.5, Q15.6) — `NOT FOUND`: saved loss/accuracy vs epoch curve PNGs and final train accuracy.
- Slide 22 (Q22.5) — `NOT FOUND`: GUI disclaimer text.
- Slide 24 (Q24.3) & Slide 25 (Q25.1) — `NOT FOUND`: 3 standalone labeled test prediction images (only 1 live screenshot exists in `outputs/screenshots/`).

## Conflicts / Unverified
- **DL vs ML benchmark versions:** `README.md` and `fix plan.md` record both the older multi-dataset DL checkpoint (`val_f1=0.7689`, `test_clean` `0.9117` acc / `0.8476` macro-F1, trained with FER 2013) and the newer Focal-Loss + `--align-faces` + `--neutral-cap 1000` checkpoint (`val_f1=0.8359`, `test_clean` `0.8883` acc / `0.8143` macro-F1, FER 2013 dropped). Newer values are used as primary.
- **Webcam holdout (`N=54`) unverified on latest models:** `eval_webcam.py` (`0.5000`) in `fix plan.md` reflects the older unaligned model and has not been re-run on the new `best.pt` or `best_ensemble.joblib`.
- **Dataset metadata file mismatch:** `dataset_43602_croissant.json` at repo root describes OpenML `FEER-Dataset` (10 virtual marker columns), not the RAF-DB / AffectNet / FER 2013 image datasets used by the pipeline.
