## added mac compatablity (you know yourself)
### zatona: (no augmentation, no shuffling) was done
# Facial Emotion Recognition (DINOv3 ConvNeXt-Base)

A 7-class facial expression recognition (FER) pipeline built on **DINOv3 ConvNeXt-Base** (`1024`-dim), trained jointly on **RAF-DB**, **FER 2013**, and **AffectNet YOLO** (`anger`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, `surprise`), with **YuNet 2-eye similarity alignment**, per-class **`logit_bias`**, and a live OpenCV webcam app.

---
## How the Project Works
```text
Input Image / Webcam Frame
  └─► YuNet Face + Eye Detector (src/data/preprocess.py)
        ├─ Eyes detected ─► align_face_eyes() (level eyes, dx=38.8, y=36.4 in 100x100)
        └─ Fallback      ─► crop_with_margin() + harmonize()
              └─► build_raw_post_transform() (224x224 bicubic + ImageNet norm)
                    └─► DINOv3 ConvNeXt-Base (1024-dim, stages.2/3 + norm fine-tuned)
                          └─► MLP Head (LayerNorm -> Linear -> GELU -> Dropout -> Linear)
                                └─► + logit_bias (configs/config.yaml) ─► Softmax
```
## Project Structure

```text
├── configs/
│   └── config.yaml                  # Paths, crop_margin (0.10), logit_bias, image_size (224), seed
├── models/
│   └── face_detection_yunet_2023mar.onnx  # OpenCV YuNet face + 5-landmark detector
├── data/                            # Raw datasets & holdouts (gitignored)
│   ├── raf-db-7emotions-20261201T160646Z-1-001/raf-db-7emotions/
│   ├── FER 2013 data/
│   ├── YOLO_format/                 # AffectNet YOLO 8-class dataset (Contempt dropped)
│   ├── webcam_calib/                # Empty by default (kept free of single-person overfitting)
│   └── webcam_eval/<emotion>/       # 54-image unseen webcam holdout
├── app/
│   └── live_fer.py                  # Live webcam FER (CAP_DSHOW, 2-eye align, IoU EMA, prob bars)
├── dinov3 source code/              # Official DINOv3 model code (read-only)
├── outputs/
│   ├── embeddings/                  # Cached 1024-dim DINOv3 embeddings (harmonized/raw/fer2013/affectnet)
│   ├── head/best.pt                 # Stage-1 frozen-embedding MLP head (gitignored)
│   ├── finetuned/best.pt            # Stage-2 fine-tuned ConvNeXt stages.2/3 + norm + head (gitignored)
│   ├── label_map.json               # Canonical 0–6 label mapping
│   ├── train_dedup_indices.json     # RAF-DB deduplicated train indices
│   ├── test_clean_indices.json      # RAF-DB clean test indices (N=3,625)
│   ├── fer_dup_indices.json         # FER 2013 near-dups vs FER/RAF test
│   └── affectnet_dup_indices.json   # AffectNet near-dups vs AffectNet/RAF/FER test
├── scripts/
│   ├── 01_check_model.py            # Verify DINOv3 weights, shapes, and fp32/fp16 timings
│   ├── 02_data_audit.py             # Image sizes, corrupt check, SHA-256/dHash dups, grids
│   ├── 02b_near_dup_check.py        # Strict dHash (Hamming 0/1/2) & closest train/test pairs
│   ├── 02c_fer_dup_check.py         # Flag FER 2013 train embeddings with cosine >= 0.90 to test
│   ├── 03_extract_embeddings.py     # Chunked RAF-DB embedding extraction (--mode)
│   ├── 03b_eval_embeddings.py       # LogReg & cosine kNN baselines + leakage/t-SNE analysis
│   ├── 06_embed_fer2013.py          # Extract FER 2013 DINOv3 embeddings
│   ├── 06b_embed_affectnet.py       # Extract AffectNet YOLO embeddings & flag test near-dups
│   ├── 04_train_head.py             # Stage-1 head (--mode, --include-fer2013, --include-affectnet)
│   ├── 04b_finetune_backbone.py     # Stage-2 fine-tuning (--include-fer2013, --include-affectnet)
│   ├── 07_tune_logit_bias.py        # Coordinate search for per-class logit_bias on curated val
│   ├── 05_predict_image.py          # Single-image emotion prediction CLI
│   ├── capture_webcam_eval.py       # Interactive OpenCV webcam frame capture (keys 0–6)
│   └── eval_webcam.py               # Evaluate on data/webcam_eval/ (--sweep-margin/offset, --dump-logits)
├── src/
│   ├── data/
│   │   ├── dataset.py               # RafDbArrowDataset, Fer2013FolderDataset, AffectNetYoloDataset
│   │   └── preprocess.py            # YuNet + 2-eye alignment, crop_to_tensor(), harmonize(), dHash
│   ├── embeddings.py                # Chunked atomic .npz extraction & .npy merging
│   └── model_loader.py              # Load DINOv3 + head/finetuned ckpt, logit_bias, predict_probs_batch()
├── tests/
│   └── test_pipeline.py             # 7 unit tests (preprocessing, label map, parity, IoU tracks)
└── requirements.txt                 # Python 3.12 dependencies (torch 2.6.0+cu124)
```

---

## Setup (Python 3.12)

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> On macOS, grant Camera permission to your terminal/IDE in **System Settings → Privacy & Security → Camera** before running the webcam app. Apple Silicon Macs automatically use **MPS** (`device: "auto"` in `configs/config.yaml`).

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
# For NVIDIA CUDA GPUs, install PyTorch CUDA wheels first:
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Required local assets (gitignored):
- **Backbone weights:** `dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth` in the project root.
- **YuNet ONNX:** `models/face_detection_yunet_2023mar.onnx` (default face + 5-landmark detector).
- **Datasets (for retraining/eval):** `RAF-DB`, `FER 2013`, and `AffectNet YOLO` under `data/`.

---

## Current Benchmarks (`val_f1=0.8359`)

Trained on deduplicated `RAF-DB + AffectNet` (FER 2013 dropped to avoid noisy `fear` labels), `--align-faces` (cached in `outputs/aligned_cache/`), `--aug-preset domain`, `WeightedFocalLoss(gamma=2.0, label_smoothing=0.05)`, and `--neutral-cap 1000` (`train=23,615`, `logit_bias=0.0`):

### Held-Out `RAF-DB test_clean` (`N=3,625`)

| Model | Setting | Acc | Macro-F1 | Excl-Neutral Macro-F1 | Anger Recall | Disgust Recall | Fear Recall | Sadness Recall | Neutral Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage-2 ConvNeXt (`outputs/finetuned/best.pt`)** | Aligned + Focal Loss (`bias=0`) | **`0.8883`** | `0.8143` | `0.7863` | **`0.8416`** | `0.6323` | `0.6462` | **`0.8646`** | `0.9932` |
| **ML `oof_stacking_ensemble` (`best_ensemble.joblib`)** | Raw (on fine-tuned aligned emb) | `0.8880` | **`0.8197`** | **`0.7928`** | — | `0.6258` | `0.6923` | — | — |
| **ML `oof_stacking_ensemble` (`best_ensemble.joblib`)** | Post-processed (`temp + logit_bias`) | `0.8869` | `0.8168` | `0.7896` | `0.8207` | **`0.6452`** | **`0.7385`** | `0.8354` | `0.9966` |
| **ML `shrinkage_lda_raw` (`best_standalone.joblib`)** | Raw (on fine-tuned aligned emb) | `0.8839` | `0.8120` | `0.7828` | — | `0.5484` | `0.6923` | — | — |

*(Previous multi-dataset `RAF-DB + FER 2013 + AffectNet` baseline without Focal Loss / neutral cap: `test_clean` `0.9117` acc / `0.8476` macro-F1, `FER 2013 test` `0.7112` acc, `AffectNet test` `0.7610` acc, `webcam_eval` `N=54` `0.5000` acc.)*

---

## Usage

```powershell
# Live webcam demo (DL) and live ML / blended demo
.venv\Scripts\python.exe app\live_fer.py
.venv\Scripts\python.exe app\live_fer_ml.py

# Single image prediction (DL or ML)
.venv\Scripts\python.exe scripts\05_predict_image.py path\to\face.jpg
.venv\Scripts\python.exe scripts\ml_predict_image.py path\to\face.jpg

# Webcam holdout evaluation (+ optional --sweep-margin, --sweep-offset, --dump-logits)
.venv\Scripts\python.exe scripts\eval_webcam.py

# Stage-2 ConvNeXt fine-tune (cached aligned crops + Focal Loss + neutral cap) -> extract aligned embeddings -> ML train + report
.venv\Scripts\python.exe scripts\04b_finetune_backbone.py --include-affectnet --aug-preset domain --align-faces --focal-gamma 2.0 --neutral-cap 1000 --epochs 5 --batch-size 32 --num-workers 2 --patience 2
.venv\Scripts\python.exe scripts\03_extract_embeddings.py --mode aligned --use-finetuned
.venv\Scripts\python.exe scripts\06b_embed_affectnet.py --mode aligned --use-finetuned
.venv\Scripts\python.exe scripts\ml_train.py --mode aligned --include-affectnet
.venv\Scripts\python.exe scripts\ml_report.py

# Unit & ML tests
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Remote Compute (Colab CLI)

For GPU-bound or compute-heavy jobs (embedding extraction, DINOv3 fine-tuning, Stage-1 head training, or large classical ML sweeps/ensembles) when running on a machine without suitable hardware, offload them to Google Colab via `colab` (`google-colab-cli`):

```bash
colab new -s fer-gpu --gpu T4
# sync code/assets & install requirements, run workload, download outputs/
colab stop -s fer-gpu
```

See [docs/colab.md](docs/colab.md) for authentication, asset syncing, execution patterns, and teardown steps.

---

## Known Limitations
- **Subtle live webcam expressions (`anger` / `sadness` vs `neutral`):** Even with `84.2%` `anger`, `86.5%` `sadness`, and `64.6%–73.9%` `fear` recall on curated `test_clean`, subtle unposed webcam expressions still lean toward `neutral` when `logit_bias=0.0` and `data/webcam_calib/` is empty.
- **RAF-DB `neutral` source gap:** RAF-DB `neutral` samples are hi-res (`≥268px`) portraits while the other 6 classes are `100×100` crops; `--neutral-cap 1000` + `WeightedFocalLoss` + `AffectNet` reduce this bias.
- **DataLoader workers:** `04b_finetune_backbone.py` defaults to `--num-workers 2` on CUDA (with picklable transforms and `outputs/aligned_cache/`); keep `num_workers=0` on CPU/MPS or uncached runs if Windows spawn issues appear.
