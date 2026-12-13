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
<<<<<<< HEAD
                    └─► DINOv3 ConvNeXt-Base (1024-dim, stages.2/3 + norm fine-tuned)
=======
                    └─► DINOv3 ConvNeXt-Base (1024-dim, extracted embeddings + norm fine-tuned)
>>>>>>> 52aa00322ab76ac81ef379a6deac992e13a9fd1a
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

<<<<<<< HEAD
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> On macOS, grant Camera permission to your terminal/IDE in **System Settings → Privacy & Security → Camera** before running the webcam app. Apple Silicon Macs automatically use **MPS** (`device: "auto"` in `configs/config.yaml`).

**Windows (PowerShell):**
=======
>>>>>>> 52aa00322ab76ac81ef379a6deac992e13a9fd1a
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

## Current Benchmarks (`outputs/finetuned/best.pt`, `val_f1=0.7689`)

Trained cleanly without blur on deduplicated `RAF-DB + FER 2013 + AffectNet` (`train=47,169`), validated on curated `RAF-DB val + FER 2013 val` (`N=6,764`), with `logit_bias` (`disgust: 0.25`, `fear: 0.25`, `happiness: 0.5`, others `0.0`):

## Final Benchmark Results
<<<<<<< HEAD

### Multi-Person Unseen Test Splits (`outputs/finetuned/best.pt`, `val_f1=0.7689`)

| Test Split | Setting | Acc | Macro-F1 | Anger Recall | Fear Recall | Sadness Recall | Neutral Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RAF-DB `test_clean`** (`N=3625`) | Raw (`bias=0`) | `0.9112` | `0.8457` | `0.8887` | `0.6000` | `0.8771` | `0.9989` |
| **RAF-DB `test_clean`** (`N=3625`) | Tuned `logit_bias` | **`0.9117`** | **`0.8476`** | **`0.8809`** | **`0.6308`** | **`0.8750`** | `0.9989` |
| **FER 2013 `test`** (`N=7178`) | Raw (`bias=0`) | `0.7112` | `0.6798` | `0.6190` | `0.5068` | `0.6135` | `0.7421` |
| **FER 2013 `test`** (`N=7178`) | Tuned `logit_bias` | **`0.7112`** | **`0.6823`** | **`0.6002`** | **`0.5518`** | **`0.5974`** | `0.7234` |
| **AffectNet `test`** (`N=2423`) | Raw (`bias=0`) | **`0.7619`** | **`0.7540`** | `0.6789` | `0.7138` | `0.7410` | `0.7000` |
| **AffectNet `test`** (`N=2423`) | Tuned `logit_bias` | `0.7610` | `0.7532` | **`0.6684`** | **`0.7264`** | **`0.7302`** | `0.6960` |

### Webcam Holdout ([scripts/eval_webcam.py](file:///C:/work/projects/ai%20CV%20project/scripts/eval_webcam.py), `N=54`)
- Overall: **`0.5000 (27/54)`** (`margin=0.10`, `logit_bias=[0.0, 0.25, 0.25, 0.5, 0.0, 0.0, 0.0]`)
- Per-class recall: `anger: 0.2857 (2/7)`, `disgust: 1.0 (9/9)`, `fear: 0.0 (0/10)`, `happiness: 0.75 (6/8)`, `neutral: 0.8 (4/5)`, `sadness: 0.1111 (1/9)`, `surprise: 0.8333 (5/6)`
- Note: Unlike the static curated benchmarks (`88.1%` anger, `63.1%–72.6%` fear, `59.7%–87.5%` sadness), on live unaligned YuNet crops subtle `sadness` (`8/9`) and `fear` (`4/10`) still tilt toward `disgust` (`+0.25` bias).
---

=======

### Multi-Person Unseen Test Splits (`outputs/finetuned/best.pt`, `val_f1=0.7689`)

| Test Split | Setting | Acc | Macro-F1 | Anger Recall | Fear Recall | Sadness Recall | Neutral Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RAF-DB `test_clean`** (`N=3625`) | Raw (`bias=0`) | `0.9112` | `0.8457` | `0.8887` | `0.6000` | `0.8771` | `0.9989` |
| **RAF-DB `test_clean`** (`N=3625`) | Tuned `logit_bias` | **`0.9117`** | **`0.8476`** | **`0.8809`** | **`0.6308`** | **`0.8750`** | `0.9989` |
| **FER 2013 `test`** (`N=7178`) | Raw (`bias=0`) | `0.7112` | `0.6798` | `0.6190` | `0.5068` | `0.6135` | `0.7421` |
| **FER 2013 `test`** (`N=7178`) | Tuned `logit_bias` | **`0.7112`** | **`0.6823`** | **`0.6002`** | **`0.5518`** | **`0.5974`** | `0.7234` |
| **AffectNet `test`** (`N=2423`) | Raw (`bias=0`) | **`0.7619`** | **`0.7540`** | `0.6789` | `0.7138` | `0.7410` | `0.7000` |
| **AffectNet `test`** (`N=2423`) | Tuned `logit_bias` | `0.7610` | `0.7532` | **`0.6684`** | **`0.7264`** | **`0.7302`** | `0.6960` |

>>>>>>> 52aa00322ab76ac81ef379a6deac992e13a9fd1a
## Usage

```powershell
# Live webcam demo ([s] save screenshot to outputs/screenshots/, [q]/[Esc]/X quit)
.venv\Scripts\python.exe app\live_fer.py

# Single image prediction
.venv\Scripts\python.exe scripts\05_predict_image.py path\to\face.jpg

# Webcam holdout evaluation (+ optional --sweep-margin, --sweep-offset, --dump-logits)
.venv\Scripts\python.exe scripts\eval_webcam.py

# Stage-1 head -> Stage-2 ConvNeXt fine-tune -> multi-person logit_bias tuning
.venv\Scripts\python.exe scripts\04_train_head.py --include-fer2013 --include-affectnet
.venv\Scripts\python.exe scripts\04b_finetune_backbone.py --include-fer2013 --include-affectnet --epochs 4 --batch-size 16 --patience 2
.venv\Scripts\python.exe scripts\07_tune_logit_bias.py

# Unit tests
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
- **Subtle webcam expressions (`fear` / `sadness`):** Even with `63%–73%` `fear` and `60%–88%` `sadness` recall on curated multi-person test splits, subtle unposed webcam expressions still tilt toward `disgust` or `neutral` (`fear=0/10`, `sadness=1/9` on the 54-image webcam holdout).
- **RAF-DB `neutral` source gap:** RAF-DB `neutral` samples are hi-res (`≥268px`) portraits while the other 6 classes are `100×100` crops; `harmonize()` + `FER 2013` + `AffectNet` reduce this bias.
<<<<<<< HEAD
- **Windows DataLoader:** Keep `num_workers=0` in training scripts to avoid Windows/macOS multiprocessing spawn issues.
=======
- **Windows DataLoader:** Keep `num_workers=0` in training scripts to avoid Windows multiprocessing spawn issues.
>>>>>>> 52aa00322ab76ac81ef379a6deac992e13a9fd1a
