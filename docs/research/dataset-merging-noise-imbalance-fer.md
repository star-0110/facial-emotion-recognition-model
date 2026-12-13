# Research: Dataset Merging Pitfalls, Label Noise Curation, and Long-Tail Imbalance Losses for FER

**Ticket:** [#11](https://github.com/star-0110/facial-emotion-recognition-model/issues/11) (Parent map: [#9](https://github.com/star-0110/facial-emotion-recognition-model/issues/9); feeds decisions [#14](https://github.com/star-0110/facial-emotion-recognition-model/issues/14) and [#16](https://github.com/star-0110/facial-emotion-recognition-model/issues/16))  
**Scope:** Primary-source investigation grounded in peer-reviewed FER / long-tail / noisy-label literature and direct audit of this repository's datasets, training/eval scripts, and logged artifacts (`main` @ `230bd4b`).  
**Standing constraint:** Keep existing on-disk datasets as-is (HF `raf-db-7emotions` `train_dedup=16,374` / `test_clean=3,625`, AffectNet YOLO, FER 2013); optimize `excl_neutral_macro_f1`, Fear/Disgust/Sadness recall, and RTX 4070 Ti live webcam accuracy (`data/webcam_eval/`), never raw 7-class RAF-DB accuracy alone.

---

## Executive Summary & Decision Inputs

1. **Multi-dataset negative transfer in our exact trio is driven by three compounding mechanisms:**
   - **Annotation drift & heavy noise in FER 2013 and AffectNet:** FER 2013 has a ~`65 ± 5%` human accuracy ceiling (Goodfellow et al., 2013) and when 10 crowd annotators re-labeled it for FER+ (Barsoum et al., ICMI 2016), top-vote `fear` collapsed **84%** (`5,121 → 813`) while `neutral` rose **90%** (`6,198 → 11,773`). AffectNet dual-annotator agreement is only **60.7%** on its 36,000-image audit subset (Mollahosseini et al., IEEE TAC 2019). Naively merging RAF-DB, AffectNet, and FER 2013 causes negative transfer because conditional distributions $P(y \mid x)$ conflict across annotator guidelines (Zeng et al., ECCV 2018; Li & Deng, IEEE TAC 2020).
   - **A dual packaging anomaly inside HF `raf-db-7emotions` (beyond the known FFHQ `neutral` shortcut):** Direct inspection of `outputs/non_100x100_grid.png`, `outputs/anger_samples_4x8.png`, `outputs/sample_grid_7x8.png`, and `outputs/embeddings/harmonized/*_labels.npy` against official RAF-DB counts (Li et al., CVPR 2017) confirms two co-located shortcuts:
     1. **`100%` (`5,132 / 5,132`)** of non-`100×100` images (`4,139` train + `993` test) are `512×512` FFHQ portraits assigned exclusively to `neutral`. Even after `harmonize()` (`0.7593` center crop + `100×100` resize), `neutral-vs-rest` LogReg accuracy remains `0.9917` (`outputs/phase3_report.md`), and RAF-only Stage-2 hits `neutral` recall `1.0000` while outputting `+15` to `+33` `neutral` logits on clean webcam faces (`outputs/phase2_webcam_top3_logits.csv`).
     2. **HF `raf-db-7emotions` `anger` (`3,255` train / `816` test) is ~4.6× larger than official RAF-DB `anger` (`705` train / `162` test)** and matches `official anger + official neutral` (`705 + 2,524 = 3,229` train; `162 + 680 = 842` test). Visual audit of `outputs/anger_samples_4x8.png` and `outputs/sample_grid_7x8.png` shows the vast majority of HF RAF-DB `anger` crops are calm/neutral `100×100` faces. Inside RAF-DB alone, in-domain OOF filtering misses this (`outputs/anger_pred_neutral.png` flags only `3` images), whereas merging with AffectNet/FER 2013 triggers severe cross-dataset `anger` vs. `neutral` label contradiction (`AffectNet test anger recall = 0.6684`, `webcam anger recall = 2/7`).
   - **Grayscale `48×48` dominance + `harmonize()` over-cropping on AffectNet:** In `scripts/04b_finetune_backbone.py`, FER 2013 supplies `~41.6%` (`~19,605 / 47,169`) of training batches and **`63.7%` (`4,307 / 6,764`) of validation**, while `AffectNet valid` is excluded (`0%` of validation). Additionally, `AffectNetYoloDataset` (`src/data/dataset.py:99-107`) crops to the YOLO face box and then feeds it into `harmonize(crop_fraction=0.7593)`, accidentally re-cropping tight `>100px` AffectNet faces.
2. **Concrete recommendations for Ticket #14 (Merging, Curation & Validation Hygiene):**
   - **Drop FER 2013 from default Stage-2 fine-tuning** (make curated `RAF-DB + AffectNet YOLO` the primary RGB training pool, keeping FER 2013 `test` as an external OOD benchmark; optionally run one controlled ablation arm with Confident-Learning-pruned FER 2013 downweighted to `w=0.2–0.3`).
   - **Use per-class calibrated Confident Learning (Northcutt et al., JAIR 2021)** — *not* a global `p_given < 0.1` cutoff (which falsely flagged `41.4%` of RAF Fear and `29.2%` of RAF Disgust in `outputs/hard_examples.json`) — to prune high-confidence label noise in **AffectNet YOLO train** (top ~10–15% off-diagonal confident joint errors) and to run a **cross-dataset OOF screen** (AffectNet-trained probe scoring HF RAF-DB `anger`) to test downweighting calm-face `anger` contamination without modifying on-disk files. Never hard-prune rare RAF-DB `fear` (`285`) or `disgust` (`715`).
   - **Downweight/cap HF RAF-DB FFHQ `neutral`** (`w_neutral_raf = 0.3–0.5` or cap to ~1,000–1,500) + retain `aug_preset=domain|full` (`degrade_hires`) so AffectNet supplies most RGB `neutral` gradients; fix `harmonize()` so `crop_fraction=0.7593` applies *only* to HF RAF-DB hi-res neutral portraits (or unify all splits under YuNet landmark alignment from #13).
   - **Fix `fer_va` duplicate leakage in all three scripts** (`scripts/04b_finetune_backbone.py:112-117`, `scripts/04_train_head.py:151-158`, `scripts/07_tune_logit_bias.py:33-36` — currently `~846 / 4,307` = `~19.7%` of `fer_va` are `cos >= 0.90` near-duplicates of `FER test` or `RAF test`), deduplicate `AffectNet valid` against all test/train splits, and switch early stopping & calibration to an **equal-weight RGB multi-dataset metric**: `0.5 * RAF_val(excl_neutral_macro_f1) + 0.5 * AffectNet_val(macro_f1)`.
3. **Concrete recommendations for Ticket #16 (Imbalance Loss, Sampling & Calibration):**
   - **Primary training loss:** **Training-time Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021)** with tuned $\tau \in [0.5, 0.8]$ (start at $\tau = 0.7$, ablate $\{0.5, 0.7, 1.0\}$) combined with **mild label smoothing ($\epsilon = 0.05$)** (Lukasik et al., ICML 2020) and **instance-balanced (within-dataset) sampling** (Kang et al., ICLR 2020).
   - **Avoid Class-Balanced Focal Loss (`gamma=2.0`) and Seesaw Loss as defaults:** Focal's $(1-p_t)^2$ term concentrates gradients on mislabeled samples under AffectNet/FER label noise (Zhang & Sabuncu, NeurIPS 2018; Ma et al., ICML 2020); `CB(0.999)` has virtually identical weight ratios (`4.00×`) to `1/sqrt(n)` (`4.08×`) on $K=7$, $\rho=16.7\times$; Seesaw Loss is designed for 1,000-class detection (`LVIS`), not 7-class FER.
   - **Replace static `configs/config.yaml` `logit_bias` with training-time LA-CE + scalar Temperature Scaling ($T$):** Fit a single scalar $T$ minimizing NLL on the clean RGB validation split (`RAF val + AffectNet val`; Guo et al., ICML 2017) and set default `logit_bias = 0`. Training-time LA-CE carves true feature-space margins for Fear/Disgust/Sadness during Stage-2 fine-tuning, while scalar $T$ calibrates confidence for `app/live_fer.py`'s temporal EMA without altering `argmax` rankings or tilting webcam Fear/Sadness into Disgust.

---

## Part 1: Root Causes of Multi-Dataset Negative Transfer in FER

### 1.1 Cross-Dataset Annotation Inconsistency & Taxonomy Drift

In facial expression recognition, naive dataset concatenation frequently degrades accuracy compared to training on a single well-curated source — a phenomenon formally documented as **inconsistent annotation bias / negative transfer**:

- **IPA2LT (Zeng, Shan, & Chen, ECCV 2018):** Demonstrated across RAF-DB, AffectNet, FER 2013, and CK+ that naively merging human-annotated FER datasets causes accuracy drops on target benchmarks because different annotation pipelines impose incompatible decision boundaries on ambiguous expressions (e.g., identical faces labeled *fear* in one corpus and *surprise* or *disgust* in another). Their LTNet / IPA2LT framework treats each dataset's label as a noisy pseudo-annotation and infers latent truth via EM-style multi-label optimization.
- **ECAN (Li & Deng, IEEE TAC 2020, `arXiv:1904.11150`):** Conducted cross-dataset transfer and dataset-classification audits across RAF-DB, AffectNet, FER 2013, SFEW, and lab corpora. Crucially, they proved that **both marginal image distributions $P(x)$ and class-conditional label distributions $P(y \mid x)$ shift sharply across FER datasets**, invalidating the standard covariate-shift assumption ($P_s(y \mid x) = P_t(y \mid x)$).
- **Annotation Bias Audit (Chen & Joo, ICCV 2021):** Quantified systematic human labeler biases in in-the-wild FER datasets (e.g., demographic and pose-conditioned skews between *anger*, *sadness*, and *happiness*) and showed models memorize annotator bias unless grounded in consistent Action Unit (AU) structure.

Comparing the **primary annotation protocols** of our exact three datasets explains why $P(y \mid x)$ conflicts so severely:

| Dataset | Primary Source | Annotation Protocol | Human Reliability / Noise Profile | Resolution & Modality | Local Repo Split Counts (7 classes) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Official RAF-DB** (reference) | Li, Deng, & Du (CVPR 2017) | ~40 independent crowd annotators per image, filtered via EM reliability algorithm | Highest single-label consistency in the wild | `100×100` aligned RGB crops | Official: `12,271` train (`hap 4,772`, `neu 2,524`, `sad 1,982`, `sur 1,290`, `dis 717`, `ang 705`, `fea 281`) / `3,068` test |
| **Local HF `raf-db-7emotions`** | `outputs/embeddings/harmonized/`, `outputs/harmonize_report.md`, `outputs/non_100x100_grid.png`, `outputs/anger_samples_4x8.png` | Repackaged HF mirror: external `512×512` FFHQ portraits used for `neutral`; official RAF-DB `neutral` appears collapsed into `anger` | **High shortcut/packaging bias:** `neutral` = 100% FFHQ `512×512`; `anger` = ~78% calm/neutral `100×100` faces; other 5 classes match official RAF-DB | `100×100` crops (6 classes) + `512×512` FFHQ (`neutral`) | `train_dedup=16,374` (`hap 4,755`, `neu 4,139`, `ang 3,253`, `sad 1,935`, `sur 1,292`, `dis 715`, `fea 285`); `test_clean=3,625` |
| **AffectNet** | Mollahosseini, Hasani, & Mahoor (IEEE TAC 2019, `arXiv:1708.03985`) | 12 human annotators; most images annotated by **1 annotator**; 36k audited by 2 annotators | **60.7% overall inter-annotator agreement** (Table 6): `Happy` 79.6%, `Neutral` 50.8%, severe confusion across `Fear`/`Surprise`/`Sad`/`Disgust`/`Anger`/`None` | In-the-wild RGB (varying res); YOLO bbox crops (`Contempt` dropped in `src/data/dataset.py:88`) | `~13,647` clean train (after dropping `1,424` test near-dups in `outputs/affectnet_dup_indices.json`); `2,423` test (`README.md:112`) |
| **FER 2013** (vs. **FER+**) | Goodfellow et al. (ICML 2013 Workshop); Barsoum et al. (ACM ICMI 2016, `arXiv:1608.01041`) | Google Image Search query scraping + automatic face centering; 1 noisy label per image | **65% ± 5% human accuracy** (Goodfellow et al., 2013). In 10-annotator **FER+** relabeling: top-vote `fear` dropped **84%** (`5,121 → 813`), `neutral` rose **90%** (`6,198 → 11,773`); contains cartoons, non-faces, and massive cross-split duplicates | `48×48` 1-channel grayscale (converted to 3-ch RGB in `src/data/dataset.py:56`) | `28,709` train (`hap 7,215`, `neu 4,965`, `sad 4,830`, `fea 4,097`, `ang 3,995`, `sur 3,171`, `dis 436`); `5,643` (`19.66%`) flagged as `cos >= 0.90` test near-dups (`outputs/fer_dup_indices.json`); `7,178` test |

**Pairwise semantic confusion directly observed in our repository's artifacts:**
- **Fear vs. Surprise / Anger / Sadness:** Anatomically, Fear (AU1+2+4+5+20+26) and Surprise (AU1+2+5+26) share raised brows, widened eyes, and dropped jaw; subtle Fear without wide-open eyes overlaps with Sadness (AU1+4+15) and brow-furrow Anger/Disgust (AU4+9). In `outputs/phase3_report.md:24` (harmonized LogReg on RAF-DB test), `fear` (`N=70`) has only `38.6%` recall, losing `22.9%` (`16/70`) to `surprise` and `15.7%` (`11/70`) to `anger`. In FER 2013, `4,097` training images are labeled `fear` — yet Barsoum et al. (2016) proved ~84% of FER 2013 `fear` fails 10-tagger consensus, meaning merging raw FER 2013 injects **~3,400 mislabeled Fear examples** (mostly Surprise, Neutral, Sadness, or dramatic movie stills) directly against RAF-DB's clean `285` Fear samples!
- **Disgust vs. Anger / Sadness:** Disgust (AU9+10+15+17) and Anger (AU4+5+7+23) share nose/brow tension and lip tightening. In `outputs/phase3_report.md:24`, `disgust` (`N=162`) loses `43.8%` (`71/162`) to `anger`. On our live webcam holdout (`data/webcam_eval/`, `N=54`, `README.md:115-119`), the reverse happens after multi-dataset training + `+0.25` Disgust `logit_bias`: subtle `sadness` (`8/9`) and `fear` (`4/10`) tilt into `disgust` (`disgust` recall `9/9`, `fear` `0/10`, `sadness` `1/9`).

### 1.2 Resolution, Grayscale, and Framing Domain Shift

1. **`48×48` grayscale vs. `224×224` RGB:** `Fer2013FolderDataset.__getitem__` (`src/data/dataset.py:54-57`) converts `48×48` grayscale images to 3 identical channels (`Image.open(path).convert("RGB")`), which `build_transform` (`src/data/preprocess.py:225`) bicubic-upsamples **4.67×** to `224×224`. At `48×48`, fine Action Units — inner-brow raiser (AU1), brow furrow (AU4), upper-lid tightness (AU7), and subtle nasolabial/nose wrinkling (AU9) — are destroyed by spatial quantization, while chroma/skin-tone cues are absent. Yet in `scripts/04b_finetune_backbone.py:107-131`, FER 2013 comprises **`~41.6%` of the combined training set (`~19,605 / 47,169`) and `63.7%` of the validation set (`4,307 / 6,764`)**. This forces unfrozen ConvNeXt `stages.2/3` filters and early-stopping checkpoints to optimize for upsampled `48×48` grayscale templates rather than live RGB webcam faces.
2. **Hidden `harmonize()` over-cropping bug on AffectNet YOLO:** `AffectNetYoloDataset.__getitem__` (`src/data/dataset.py:96-107`) crops the raw image to the YOLO bounding box whenever `bw < 0.95 or bh < 0.95`, and then calls `self.transform(img)`. In default mode (`preprocess_mode="harmonized"`, `--align-faces` off), `build_train_transform` (`src/data/preprocess.py:259`) applies `harmonize(img, crop_fraction=0.7593)` to **every image with `max(size) > 100`**. Because `0.7593` was derived exclusively to strip wide FFHQ portrait margins down to tight RAF-DB crops (`0.6758 / 0.8900 = 0.7593`, `outputs/harmonize_report.md:6-12`), applying it to an already-cropped `>100px` AffectNet face trims another **24%** off the forehead, eyebrows, and chin — cropping out the exact facial landmarks that disambiguate Surprise, Fear, and Sadness!

### 1.3 The HF `raf-db-7emotions` Dual Packaging Shortcut (FFHQ `neutral` + Contaminated `anger`)

Direct audit of our local dataset artifacts uncovers **two tightly coupled packaging artifacts** in HF `raf-db-7emotions` (relative to official RAF-DB in Li et al., CVPR 2017):

1. **FFHQ `512×512` hi-res `neutral` shortcut (known, quantified):**
   - `outputs/non_100x100_grid.png` reports `5,132` non-`100×100` images across train+test, matching `4,139` (train `neutral`) + `993` (test `neutral`) = **`5,132`** (`100.0%`). Visually, every tile in `outputs/non_100x100_grid.png` and `outputs/neutral_samples_4x8.png` is a `512×512` FFHQ portrait (wide framing with shoulders/hats/microphones, DSLR depth-of-field bokeh, crisp illumination).
   - `harmonize()` removes aspect/scale disparity (`face_width/image_width: 0.6758 → 0.8900`), yet `neutral-vs-rest` accuracy on frozen DINOv3 embeddings only falls from `0.9966` (`raw`) to `0.9917` (`harmonized`) for LogReg (`outputs/phase3_report.md:32-34`), because DINOv3 still sees FFHQ DSLR noise statistics, bokeh backgrounds, and uniform FFHQ eye geometry.
   - Consequently, RAF-only Stage-2 ConvNeXt achieves `neutral` recall = `1.0000` on `test_clean` (`outputs/baseline/test_clean_baseline.txt:4`), while classifying nearly every clean RGB webcam frame as `neutral` with logits `+15` to `+33` (`outputs/phase2_webcam_top3_logits.csv:2-55`) — forcing an earlier `-10.0` `neutral_logit_offset` hack (`git show 91dc6c6`).

2. **Co-located finding — HF `raf-db-7emotions` `anger` absorbs official RAF-DB `neutral`:**
   - Comparing class counts directly against Li et al. (CVPR 2017) official RAF-DB basic-emotion counts:

| Class | Official RAF-DB Train (`N=12,271`) | Local HF `raf-db-7emotions` Train (`N=16,376`) | Ratio (Local / Official) | Visual Evidence in Local Grids |
| :--- | ---: | ---: | ---: | :--- |
| `happiness` | 4,772 | 4,755 | 1.00× | Authentic RAF-DB `100×100` crops (`outputs/sample_grid_7x8.png`) |
| `sadness` | 1,982 | 1,935 | 0.98× | Authentic RAF-DB `100×100` crops |
| `surprise` | 1,290 | 1,292 | 1.00× | Authentic RAF-DB `100×100` crops |
| `disgust` | 717 | 715 | 1.00× | Authentic RAF-DB `100×100` crops |
| `fear` | 281 | 285 | 1.01× | Authentic RAF-DB `100×100` crops |
| **`anger`** | **705** | **3,255** | **4.62×** | **~75–80% calm/neutral `100×100` faces** (`outputs/anger_samples_4x8.png`, Row 1 of `outputs/sample_grid_7x8.png`: 7 of 8 random tiles are calm/neutral!) |
| **`neutral`** | **2,524** | **4,139** | **1.64×** | **100% `512×512` FFHQ portraits** (`outputs/non_100x100_grid.png`, `outputs/neutral_samples_4x8.png`) |

   - Note the exact arithmetic: official `anger (705) + neutral (2,524) = 3,229` vs. local `anger = 3,255` (and on test: official `anger (~162) + neutral (~680) = 842` vs. local `anger = 816`).
   - **Downstream consequences directly visible in repo metrics:**
     - Inside RAF-DB alone, `anger` acts as a catch-all bucket for calm/low-intensity `100×100` faces, stealing `304` false positives from the other 5 emotion classes in `outputs/phase3_report.md:24` (`71` from `disgust`, `94` from `sadness`, `73` from `surprise`, `55` from `happiness`, `11` from `fear`).
     - In-domain RAF-DB OOF noise detection (`scripts/03b_eval_embeddings.py:175-196`) is **completely blind** to this contamination (`outputs/anger_pred_neutral.png` flagged only `3` images out of `3,255`!) because within RAF-DB, `neutral` exclusively means `512×512` FFHQ portraits, so an in-domain classifier learns: *"calm `100×100` face → `anger`; FFHQ portrait → `neutral`."*
     - In `outputs/phase2_webcam_top3_logits.csv:36-40`, **5 out of 5** webcam `neutral` frames have `top2 = anger`, and in `outputs/baseline/eval_webcam.txt:14`, the RAF-only MLP predicted `neutral → anger (0.61)`.
     - When merged with AffectNet and FER 2013 (both of which label calm faces as `neutral`), those ~2,500 calm faces labeled `anger` in HF `raf-db-7emotions` directly fight AffectNet/FER `neutral` and true `anger` — explaining why the multi-dataset model drops to **`0.6684` `anger` recall on AffectNet `test`** (its worst AffectNet class) and **`2/7` (`28.6%`) `anger` recall on `webcam_eval`** (`README.md:113,117`).

---

## Part 2: Evidence-Backed Merging, Curation & Hygiene Strategies (for Ticket #14)

### 2.1 Keeping vs. Downweighting vs. Dropping FER 2013

| Option | Effect on FFHQ Neutral Shortcut | Label Noise & Domain Shift Impact | Verdict for Ticket #14 |
| :--- | :--- | :--- | :--- |
| **Keep raw FER 2013 (current `ConcatDataset`)** | Breaks FFHQ shortcut, **but** at huge cost | Injects `~19,605` `48×48` grayscale images (`41.6%` of train), `~84%` noisy `fear` (Barsoum et al., 2016), and `63.7%` of val (`~19.7%` test-leaked) | **Reject.** Primary cause of grayscale drift and validation distortion. |
| **Drop FER 2013 from Stage-2 training (curated `RAF-DB + AffectNet YOLO`)** | AffectNet YOLO supplies diverse in-the-wild **RGB `neutral`** faces + rich RGB `fear`/`disgust`/`sadness` without grayscale shift | Eliminates `48×48` upsampling artifacts and FER 2013's extreme `fear` noise; keeps FER 2013 `test` (`N=7,178`) as a clean zero-leakage OOD stress test | **Recommended default primary arm** for #14. |
| **Confident-Learning-filtered + heavily downweighted FER 2013 (`w = 0.2–0.3`, excluded from early-stopping val)** | Adds extra non-FFHQ `neutral`/`angry` diversity | Retains only high-agreement FER 2013 samples (pruning ~30–50% noisy `fear`/`sadness` via CL + AffectNet cross-agreement) and caps gradient share to `<15%` | **Recommended secondary ablation arm** only if `RAF + AffectNet` underperforms on low-res/dark webcam frames or FER 2013 OOD gate. |

**Why AffectNet alone breaks the FFHQ shortcut better than FER 2013:** The original motivation for adding FER 2013 was neutralizing the HF RAF-DB FFHQ `neutral` shortcut and boosting `fear`/`disgust` counts. AffectNet YOLO (`~13,647` clean RGB training images across all 7 classes, matching real webcam color/texture) solves **both** needs in native RGB without FER 2013's `48×48` grayscale blur or `436`-sample `disgust` scarcity.

### 2.2 Label Noise Curation: Confident Learning vs. SCN / RUL / EAC

#### Why Our Current Naive OOF Filter (`p_given < 0.1`) Fails on Imbalanced FER
`scripts/03b_eval_embeddings.py:175-196` runs 5-fold unweighted `LogisticRegression` on frozen DINOv3 embeddings and flags all samples with $\hat{p}(\tilde{y}_i \mid x_i) < 0.1$. Auditing `outputs/hard_examples.json` (`N=687`) proves why a **global fixed probability threshold is dangerous under class imbalance**:

| Class | RAF Train Count | Flagged (`p_given < 0.1`) | % of Class Flagged | Visual Audit (`outputs/*_hard_examples_4x8.png`) |
| :--- | ---: | ---: | ---: | :--- |
| `fear` | 285 | **118** | **41.4%** | Mostly **authentic fear faces** (`#615`, `#6236`, `#5374`, `#12129`, `#15416`, `#1587`, `#6522`, `#10888`) suppressed by rare class prior! |
| `disgust` | 715 | **209** | **29.2%** | Mix of genuine teeth-baring disgust (`#15959`, `#2789`, `#4382`, `#14971`, `#16141`) and real noise |
| `surprise` | 1,292 | 105 | 8.1% | Moderate hard/ambiguous faces |
| `sadness` | 1,935 | 118 | 6.1% | Moderate |
| `anger` | 3,255 | 67 | 2.1% | Misses ~2,500 calm/neutral faces because `neutral` = FFHQ in RAF-DB |
| `happiness` | 4,755 | 65 | 1.4% | Low |
| `neutral` | 4,139 | **5** | **0.12%** | Near-zero because FFHQ shortcut guarantees $\hat{p}(\text{neutral}) \approx 1.0$ |

Pruning based on `p_given < 0.1` would delete nearly **half of RAF-DB's clean Fear training data**!

#### Primary-Source Solution: Confident Learning (Northcutt, Jiang, & Chuang, JAIR 2021)
Confident Learning (`arXiv:1911.00068`; reference library `cleanlab`) solves this mathematically via **per-class self-confidence thresholds**:
1. Compute out-of-fold (OOF) predicted probabilities $\hat{p}(\tilde{y} = j \mid x; \theta)$ via 5-fold stratified CV (using calibrated, temperature-scaled or prior-adjusted classifiers on our existing frozen 1024-d DINOv3 embeddings — takes seconds on CPU!).
2. Compute each class $j$'s adaptive threshold $t_j$ as the expected self-confidence over all examples **given** noisy label $\tilde{y} = j$:
   $$t_j = \frac{1}{|X_{\tilde{y}=j}|} \sum_{x \in X_{\tilde{y}=j}} \hat{p}(\tilde{y}=j \mid x; \theta), \quad X_{\tilde{y}=j} = \{x \in X : \tilde{y} = j\}$$
   Because rare classes (`fear`, `disgust`) naturally have lower mean self-confidence $t_j$, examples are *not* falsely flagged simply for having lower raw probability than `happiness`.
3. Construct the **confident joint** count matrix $C_{\tilde{y}=i, y^*=j}$, counting examples given label $\tilde{y}=i$ whose predicted probability for another class $j$ clears $t_j$ ($\hat{p}(\tilde{y}=j \mid x; \theta) \ge t_j$, resolving ties via $\arg\max_k \hat{p}(\tilde{y}=k \mid x; \theta)$).
4. Rank and prune off-diagonal errors via `prune_by_noise_rate` or `both` (removing only the lowest self-confidence / largest margin-discrepancy errors matching estimated off-diagonal noise counts $Q_{\tilde{y}, y^*}$).

**Concrete Curation Protocol per Dataset (respecting the on-disk dataset constraint):**
- **AffectNet YOLO train (~13,647 clean rows):** Run 5-fold OOF Confident Learning (on L2-normalized frozen DINOv3 embeddings with `ShrinkageLDA` + `LogisticRegression` soft-voting ensemble, temperature-calibrated). Prune (or assign sample weight `0.0` in a clean manifest JSON `outputs/affectnet_clean_indices.json`) the confident off-diagonal label errors (`prune_by_noise_rate`, capping removal at `≤15–20%` per class so minority classes are never hollowed out). Audit the top 32 pruned tiles visually before locking.
- **FER 2013 train (ONLY if tested in an ablation arm):** Run 5-fold OOF Confident Learning **plus** cross-dataset scoring from an AffectNet-trained probe; keep only examples that pass CL (or where AffectNet probe agrees / places given label in top-2), specifically targeting FER 2013's documented 84% `fear` noise.
- **HF RAF-DB train (`train_dedup=16,374`):**
  - **Do NOT hard-prune RAF-DB `fear` (`285`) or `disgust` (`715`)** — every authentic minority crop is precious.
  - **Test cross-dataset OOF screening on HF RAF-DB `anger` (`3,255`)** as a dedicated ablation in #14: score HF RAF-DB `anger` train embeddings using a probe fit on CL-cleaned `AffectNet` train. Samples given `anger` with $P_{\text{AffectNet}}(\text{neutral} \mid x) \ge t_{\text{neutral}}$ (and low $P_{\text{AffectNet}}(\text{anger} \mid x)$) are the collapsed official RAF-DB `neutral` faces. Downweighting them (`w = 0.2` or masking them out in an ablation arm) resolves the cross-dataset `anger` vs. `neutral` conflict *without touching on-disk data*. Note: because RAF-DB `test_clean` shares the same HF packaging on `anger`, evaluate that ablation primarily on **AffectNet `test`**, **FER 2013 `test`**, **`webcam_eval`**, and **RAF-DB `test_clean` non-anger/non-neutral recall** (Fear/Disgust/Sadness/Surprise/Happiness) rather than raw RAF `anger` accuracy alone!

#### In-Training Noise-Robust FER Methods (SCN, RUL, EAC) — Primary-Source Comparison

Peer-reviewed FER benchmarks evaluate synthetic symmetric noise (10–30%) on RAF-DB, FERPlus, and AffectNet (exact Table 1 numbers from Zhang et al., ECCV 2022, `arXiv:2207.10299`):

| Method | Venue | Core Mechanism | RAF-DB (30% noise) | FERPlus (30% noise) | AffectNet (30% noise) | Fit for Our DINOv3 ConvNeXt Pipeline |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Baseline CE** | — | Standard cross-entropy | 75.50% | 79.77% | 52.16% | Memorizes noisy labels rapidly when fine-tuning |
| **SCN** (Wang et al., `arXiv:2002.10392`) | CVPR 2020 | Self-attention importance weighting + rank regularization + **hard relabeling** of bottom-ranked uncertain samples | 77.45% | 82.20% | 54.60% | **Not recommended:** Hard relabeling is brittle under cross-dataset annotation bias (can flip genuine subtle Fear into Neutral/Surprise) and trails RUL/EAC by 4.6–7.0 pts. |
| **RUL** (Zhang et al., NeurIPS 2021) | NeurIPS 2021 | Auxiliary uncertainty branch + **uncertainty-weighted feature mixup** + add-up loss | 82.06% | 83.90% | 56.93% | Strong, but adds auxiliary uncertainty head & custom feature-mixup schedule. |
| **EAC** (Zhang et al., `arXiv:2207.10299`) | ECCV 2022 | **Erasing Attention Consistency:** random erasing + MSE/KL consistency between original and horizontally flipped Class Activation Maps (CAMs) | **84.42%** | **85.44%** | **58.91%** | **Best in-training candidate if needed:** Zero extra parameters at inference, naturally compatible with our existing `RandomHorizontalFlip` + `RandomErasing` (`src/data/preprocess.py:287,305`) and ConvNeXt Stage-3/4 spatial maps; costs ~2× training forward compute (2nd flipped pass). |
| **Label Smoothing ($\epsilon=0.05$)** (Lukasik et al., `arXiv:2003.02819`) | ICML 2020 | Softens one-hot targets; mathematically connected to loss correction under label noise | Competitive in mild–moderate noise | — | — | **Already implemented** (`--label-smoothing 0.05` in `scripts/04b_finetune_backbone.py:66`); keep at `0.05` (avoid `≥0.1` in high-noise regimes where Wei et al., ICML 2022 show over-smoothing). |

**Synthesis for #14/#16:** Combine **offline OOF Confident Learning pruning on AffectNet** (zero runtime overhead, auditable JSON manifest) + **mild label smoothing (`0.05`)** as the clean baseline; reserve **EAC flip-attention consistency** as an optional follow-up ablation only if noisy-label memorization still degrades validation Macro-F1 after CL curation.

### 2.3 Dataset-Balanced Batching, Source Weighting & Mitigating the FFHQ Shortcut

Because `ConcatDataset` (`scripts/04b_finetune_backbone.py:116,127`) samples uniformly across concatenated rows, raw dataset sizes dictate gradient share. To prevent AffectNet (or FER 2013) from drowning RAF-DB while still extinguishing the FFHQ `neutral` shortcut:

1. **Per-source sample/loss weighting (or stratified source-balanced batches):**
   - Set per-dataset base weights $\alpha_d$: `RAF-DB (non-neutral) = 1.0`, `AffectNet (CL-clean) = 0.8–1.0`, `RAF-DB FFHQ neutral = 0.3–0.5` (or cap RAF `neutral` to `1,000–1,500` stratified samples per epoch so AffectNet's diverse in-the-wild RGB `neutral` faces dominate the `neutral` class gradient rather than `512×512` FFHQ studio portraits).
   - If an ablation includes CL-cleaned FER 2013, cap its loss weight at `0.2–0.3` (or `<15%` of each batch).
2. **Fix the `harmonize()` crop-fraction leak on AffectNet (`src/data/dataset.py:99-107` + `src/data/preprocess.py:124-138`):**
   - When using `--align-faces` (YuNet landmark similarity alignment from #13), all datasets pass through unified eye-aligned crops, automatically eliminating the `0.7593` double-crop bug.
   - When falling back to unaligned `harmonize`, apply `crop_fraction=0.7593` **only** to `RafDbArrowDataset` hi-res images (`max(size) > 100`), never to already-cropped `AffectNetYoloDataset` images (use `crop_fraction=1.0` + `INTER_AREA` resize to `100×100` for AffectNet crops).
3. **Keep `aug_preset=domain` or `full` (`degrade_hires`) during Stage-2 training:** Probabilistic downscale (`min_scale=64`), JPEG (`40–85`), mild `3×3` blur (`p=0.15`), Gaussian grain, and `20%` grayscale (`src/data/preprocess.py:268-285`) destroy residual FFHQ high-frequency DSLR cues so the backbone cannot cheat on `neutral`.

### 2.4 Fixing Validation Leakage & Defining the Canonical Multi-Person Validation Split

#### Complete Codebase Audit of Duplicate Leakage Bugs
1. **`fer_va` near-duplicate leakage exists in THREE scripts (not just `04b`):**
   - `scripts/04b_finetune_backbone.py:112-117`: builds `fer_tr_clean = [int(i) for i in fer_tr_idx if int(i) not in dup_set]`, then appends raw `Subset(fer_va_full, fer_va_idx.tolist())` to `val_ds`.
   - `scripts/04_train_head.py:151-158`: identical bug — filters `dup_set` from `fer_tr`, appends unfiltered `fer_va` to `x_va` / `y_va`.
   - `scripts/07_tune_logit_bias.py:33-36`: never loads `fer_dup_indices.json` at all — fits `logit_bias` on unfiltered `fer_va_idx`.
   - **Exact magnitude:** `outputs/fer_dup_indices.json` contains **`5,643` / `28,709` (`19.66%`)** FER 2013 training indices with `cos >= 0.90` to `FER test` or `RAF test`. With `StratifiedShuffleSplit(test_size=0.15)`, **`~846` of the `4,307` FER validation images (`~19.7%` of `fer_va`, `~12.5%` of the combined `6,764` validation split)** are test near-duplicates!
2. **Additional deduplication blind spots found in `02c` and `06b`:**
   - `scripts/02c_fer_dup_check.py:30-40` checks `fer_tr` vs. `fer_te` and `raf_te`, but **omits `aff_te`** and **within-FER-train duplicates** (which leak across `fer_tr` ↔ `fer_va`).
   - `scripts/06b_embed_affectnet.py:51-62` checks `aff_tr` vs. `aff_te`, `raf_te`, `fer_te` (`1,424` flagged in `outputs/affectnet_dup_indices.json`), but **never checks `aff_valid`** against `aff_te`/`raf_te`/`fer_te` or `aff_tr` — and `04b_finetune_backbone.py` never adds `aff_valid` to `val_ds`!

#### Canonical Hygiene Fix & Validation Split Contract (for Ticket #14)
1. **Deduplicate BEFORE splitting (or filter both train and val):**
   - For FER 2013 (if used in any script): filter `fer_dup_indices.json` out of *both* `fer_tr_idx` and `fer_va_idx` (and extend `02c_fer_dup_check.py` to also check against `aff_te` and within-train `cos >= 0.95` clusters so `fer_tr` and `fer_va` share no near-duplicates).
   - For AffectNet `valid`: extend `06b_embed_affectnet.py` to generate `outputs/affectnet_valid_dup_indices.json` flagging any `aff_valid` sample with `cos >= 0.90` against `aff_te`, `raf_te`, `fer_te`, or `aff_tr` (and `raf_tr`).
2. **Canonical RGB multi-person validation split for early stopping & temperature calibration:**
   - Use **RAF-DB `head/val` (`N=2,457`, strictly disjoint from `head/train` and `test_clean`) + deduplicated `AffectNet valid`**, evaluated **separately per dataset and combined with equal dataset weight**:
     $$S_{\text{val}} = 0.5 \cdot \text{MacroF1}_{\text{excl\_neutral}}(\text{RAF}_{\text{val}}) + 0.5 \cdot \text{MacroF1}_{7\text{-class}}(\text{AffectNet}_{\text{val\_clean}})$$
   - **Why this metric is leak-proof and shortcut-proof:** (a) Excluding FFHQ `neutral` from the RAF-DB term prevents checkpoint selection from rewarding the FFHQ shortcut; (b) keeping 7-class `MacroF1` on RGB `AffectNet valid` ensures true RGB `neutral`, `anger`, `fear`, `disgust`, and `sadness` all govern early stopping; (c) equal `0.5/0.5` weighting stops a larger noisy split from dominating model selection (`0%` grayscale FER 2013 dominance).

---

## Part 3: Long-Tail Imbalance Losses, Sampling & Calibration (for Ticket #16)

### 3.1 Exact Imbalance Geometry on Our 7-Class FER Problem

Unlike 1,000-class detection benchmarks (`LVIS` / `iNaturalist`, $\rho > 1,000\times$), 7-class FER exhibits **moderate long-tail imbalance** ($\rho = n_{\max}/n_{\min} = 4,755 / 285 = 16.68\times$ on RAF-DB `train_dedup`, and even lower once AffectNet is merged). Computing exact class weights and logit-margin offsets on RAF-DB `train_dedup` (`N=16,374`) reveals how each loss behaves numerically:

| Class | RAF `train_dedup` Count ($n_j$) | Prior $\pi_j$ | `1/n` (norm.) | `1/sqrt(n)` (norm., current `04b`) | CB-Loss $\beta=0.999$ (norm.) | CB-Loss $\beta=0.9999$ (norm.) | LDAM $\Delta_j \propto n_j^{-1/4}$ ($\max=0.5$) | LA-CE Margin Offset $-\tau\log\pi_j$ (med.-centered, $\tau=1.0$) | LA-CE Margin Offset ($\tau=0.7$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anger` | 3,253 | 0.1987 | 0.31 | 0.63 | 0.63 | 0.34 | 0.272 | -0.519 | -0.364 |
| `disgust` | 715 | 0.0437 | 1.41 | 1.34 | 1.18 | 1.39 | 0.397 | +0.996 | +0.697 |
| **`fear`** | **285** | **0.0174** | **3.53** | **2.13** | **2.43** | **3.40** | **0.500** | **+1.915** | **+1.341** |
| `happiness` | 4,755 | 0.2904 | 0.21 | 0.52 | 0.61 | 0.25 | 0.247 | -0.899 | -0.629 |
| `neutral` | 4,139 | 0.2528 | 0.24 | 0.56 | 0.61 | 0.28 | 0.256 | -0.760 | -0.532 |
| `sadness` | 1,935 | 0.1182 | 0.52 | 0.82 | 0.71 | 0.54 | 0.310 | +0.000 | +0.000 |
| `surprise` | 1,292 | 0.0789 | 0.78 | 1.00 | 0.83 | 0.79 | 0.343 | +0.404 | +0.283 |
| **Ratio (`fear`/`happy`)** | **1 : 16.68** | — | **16.68×** | **4.08×** | **4.00×** | **13.47×** | $\Delta=+0.253$ | **+2.814 nats** | **+1.970 nats** |

### 3.2 Head-to-Head Loss Comparison (Primary-Source Theory + Local Evidence)

#### 1. Training-Time Logit-Adjusted Cross-Entropy (LA-CE) — **Recommended Primary**
- **Primary source:** Menon, Jayasumana, Rawat, Jain, Veit, & Kumar (ICLR 2021, `arXiv:2007.07314`).
- **Formulation (with optional mild label smoothing $\epsilon = 0.05$):**
  $$\mathcal{L}_{\text{LA}}(y, f(x)) = -\sum_{k=1}^{K} q_k \log \frac{\exp\big(f_k(x) + \tau \log \pi_k\big)}{\sum_{j=1}^{K} \exp\big(f_j(x) + \tau \log \pi_j\big)}, \quad q_k = (1-\epsilon)\mathbb{1}[k=y] + \frac{\epsilon}{K}$$
  - **Sign check:** Adding $+\tau \log \pi_k$ inside the *training* softmax penalizes rare classes ($\log \pi_{\text{fear}} = -4.051 \ll \log \pi_{\text{happy}} = -1.236$), compelling the backbone + head to output a raw logit $f_{\text{fear}}(x)$ that is $\tau \log(\pi_{\text{happy}}/\pi_{\text{fear}}) = +2.814\,\tau$ nats higher to equalize posterior probability. At **inference**, evaluate raw $f(x)$ (or calibrated $\text{softmax}(f(x)/T)$) with **no post-hoc `logit_bias`**.
- **Why it wins on noisy 7-class FER:**
  1. **Fisher consistency:** Menon et al. (2021) prove $\mathcal{L}_{\text{LA}}$ is Fisher-consistent for minimizing balanced error rate at $\tau = 1$ — unlike sample re-weighting ($w_y \mathcal{L}_{\text{CE}}$), which can collapse to the same unweighted max-margin separator in overparameterized neural nets while amplifying gradient variance on rare classes.
  2. **Noise-safe gradients:** Unlike Focal Loss, LA-CE applies a *class-level* prior shift, not a *sample-level* $(1-p_t)^\gamma$ hard-example multiplier, so mislabeled AffectNet/FER images do not hijack gradient updates. Pairing with $\epsilon = 0.05$ label smoothing (Lukasik et al., ICML 2020, `arXiv:2003.02819`) further dampens memorization of noisy labels.
  3. **Macro-F1 tuning via $\tau \in [0.5, 0.8]$:** Balanced error ($\tau=1.0$) maximizes macro-recall, which can slightly over-predict `fear` and hurt `fear` precision (thus Macro-F1). Tuning $\tau \in \{0.5, 0.7, 1.0\}$ (default $\tau = 0.7$, where `fear` vs `happy` margin is `+1.97` nats) hits the Macro-F1 sweet spot while keeping logits calibrated.
  4. **Local codebase evidence (`outputs/ml/imbalance_study_harmonized.json`):** On frozen RAF-DB 5-fold CV, `unweighted__none__prior_adjustment` (post-hoc Menon LA) achieved **`0.7035` Macro-F1** (`excl_neutral 0.6590`, `disgust 0.3413`, `fear 0.4246`), outperforming `inverse_sqrt__none__none` (`0.6982`, LL `0.6037`), `effective_number__none__none` (`0.6945`, LL `0.6111`), and `balanced__none__none` (`0.6802`, LL `0.6468`). Training-time LA-CE extends this gain directly into ConvNeXt `stages.2/3` representation learning!

#### 2. Class-Balanced Focal Loss (`gamma=2.0`) — **Not Recommended as Default on Noisy FER**
- **Primary sources:** Cui, Jia, Lin, Song, & Belongie (CVPR 2019, `arXiv:1901.05555`); Lin, Goyal, Girshick, He, & Dollár (ICCV 2017, `arXiv:1708.02002`); Zhang & Sabuncu (NeurIPS 2018, GCE); Ma et al. (ICML 2020, `arXiv:2006.13554` / APL).
- **Formulation:** $\mathcal{L}_{\text{CB-Focal}}(y, p) = \frac{1-\beta}{1-\beta^{n_y}} (1 - p_y)^\gamma (-\log p_y)$.
- **Three concrete failure modes on our task:**
  1. **Amplifies label noise:** With $\gamma = 2.0$, a clean easy sample ($p_y = 0.9$) gets weight `0.01`, whereas a **mislabeled** AffectNet/FER sample ($p_y = 0.05$) gets weight `0.9025` (**90× higher relative weight!**). Under AffectNet's ~39% inter-annotator disagreement and FER 2013's ~35% noise, Focal Loss ($\gamma = 2.0$) systematically focuses gradients on annotation errors (Zhang & Sabuncu, NeurIPS 2018; Ma et al., ICML 2020).
  2. **Effective-number weights collapse to `1/sqrt(n)` at $K=7$:** As shown in §3.1, `CB(0.999)` gives a `4.00×` `fear/happy` ratio vs. `1/sqrt(n)`'s `4.08×` (and `CB(0.9999)` explodes to `13.47×`, behaving like unstable `1/n`). In our own `outputs/ml/imbalance_study_harmonized.json`, `effective_number` (`beta=0.999`) slightly trailed `inverse_sqrt` (`0.6945` vs. `0.6982` Macro-F1; `0.6111` vs. `0.6037` log-loss).
  3. **Compound over-weighting risk:** Stacking `CB` weights with `(1-p_y)^2` *and* multi-dataset noise makes optimization hypersensitive to $\beta$ and $\gamma$. If tested at all as an ablation in #16, restrict to **CL-cleaned data only** with mild $\gamma \in \{0.5, 1.0\}$.

#### 3. `1/sqrt(n)` Class-Weighted CE + Label Smoothing (`0.05–0.1`) — **Strong Baseline Control**
- **Local evidence:** Currently implemented in `scripts/04b_finetune_backbone.py:153-157`; achieved `0.8298` (RAF-only) and `0.8476` (multi-dataset) Macro-F1 on `test_clean`, and `0.6982` CV Macro-F1 in `imbalance_study_harmonized.json`.
- **Limitations vs. LA-CE:** Lacks Fisher consistency for balanced error (Menon et al., ICLR 2021); inflates log-loss (`0.5581 → 0.6037` in local CV) by distorting posterior calibration; requires a separate post-hoc fix (`07_tune_logit_bias.py`) to close minority recall gaps. Retain as the exact control baseline in #16's ablation matrix to verify LA-CE beats it cleanly.

#### 4. LDAM-DRW — **Useful Structural Insight, Secondary to LA-CE**
- **Primary source:** Cao, Wei, Gaidon, Arechiga, & Ma (NeurIPS 2019, `arXiv:1906.07413`).
- **Mechanism:** Class-dependent margin $\Delta_j = C / n_j^{1/4}$ subtracted from the ground-truth logit $z_y$ inside softmax, paired with **Deferred Re-Weighting (DRW)** (train unweighted during early representation learning, activate re-weighting after learning rate decay).
- **Takeaway for our pipeline:** Menon et al. (ICLR 2021) show LA-CE generalizes LDAM's margin intuition cleanly with Fisher consistency and without a discontinuous mid-training loss jump (important during short 6–10 epoch fine-tuning of a pretrained DINOv3 backbone). However, LDAM-DRW and Kang et al. (ICLR 2020) share one vital lesson: **never apply heavy `1/n` re-weighting or aggressive class-balanced oversampling while unfreezing backbone stages**, or pretrained DINOv3 features will overfit minority identities.

#### 5. Seesaw Loss — **Skip (Wrong Regime)**
- **Primary source:** Wang et al. (CVPR 2021, `arXiv:2008.10032`).
- **Mechanism:** Dynamically scales negative-class logits via a cumulative-count mitigation factor $M_{ij} = (N_j / N_i)^p$ ($N_j < N_i$) and false-positive compensation factor $C_{ij}$.
- **Why to skip:** Built to stop `1,000+` head/background classes in LVIS instance segmentation from overwhelming tail classifiers with negative gradients. With only $K=7$ classes and $\rho \approx 16.7\times$, Seesaw adds stateful cumulative counters and extra hyperparameters (`p`, `q`) with no Fisher-consistency guarantee or benefit over LA-CE.

| Loss Function | Fisher Consistent (Balanced Error) | Behavior Under 20–40% FER Label Noise | Calibration Quality (Log-Loss / ECE) | Hyperparameters | Recommendation for #16 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Logit-Adjusted CE + LS (`0.05`)** (Menon 2021) | **Yes** ($\tau=1$) | **High robustness** (no sample hard-mining; LS dampens noise) | **Best** (smooth, single scalar $T$ calibrates cleanly) | $\tau \in [0.5, 0.8]$, $\epsilon=0.05$ | **Primary choice** |
| **`1/sqrt(n)` Weighted CE + LS (`0.05`)** (Current) | No | Good (mild $4.08\times$ weight cap) | Moderate (inflates LL `0.558 → 0.604` before $T$) | $\epsilon=0.05$ | **Baseline control arm** |
| **CB-Focal (`gamma=2.0`)** (Cui 2019 + Lin 2017) | No | **Poor** ($(1-p_t)^2$ focuses gradients on mislabeled faces) | Mixed (under-confident / sensitive to noise) | $\beta, \gamma$ | **Avoid as default** (optional CL-only $\gamma \le 1.0$) |
| **LDAM-DRW** (Cao 2019) | Margin-bound (approx.) | Moderate–Good (DRW protects early features) | Requires post-hoc $T$ (margin shifts scale) | $C$, DRW epoch | Optional secondary arm |
| **Seesaw Loss** (Wang 2021) | No | Moderate (compensation factor reacts to noisy FPs) | Uncalibrated | $p, q$ | **Drop (out of regime for $K=7$)** |

### 3.3 Sampling vs. Loss-Level Balancing

- **Kang et al. (ICLR 2020, `arXiv:1910.09217`, *Decoupling Representation and Classifier for Long-Tailed Recognition*):** Proved rigorously that **instance-balanced (uniform) sampling learns strictly higher-quality visual representations** than class-balanced oversampling or square-root resampling, because repeating the same rare images (`242` RAF-DB Fear crops repeated `17×` per epoch!) causes deep backbones to memorize specific identities, lighting, and crops rather than generalizable facial Action Units.
- **Concrete rule for #14/#16:**
  - Use **dataset-level weighting** (controlling RAF vs. AffectNet vs. RAF-FFHQ-neutral gradient share, §2.3), **NOT within-dataset class-balanced oversampling** during ConvNeXt Stage-2 fine-tuning.
  - Handle within-dataset class imbalance cleanly via **training-time Logit-Adjusted CE ($\tau \in [0.5, 0.8]$)** computed over the *effective* combined class prior $\pi_k$ (weighted by each dataset's sampling weight $\alpha_d$).

### 3.4 Why Training-Time Logit Adjustment + Temperature Scaling Beats Static `configs/config.yaml` `logit_bias`

Our current production inference path (`src/model_loader.py:125-148`, `configs/config.yaml:16-23`, `scripts/07_tune_logit_bias.py`) suffers from **four compounding structural flaws**:

1. **Double-imbalance stacking:** `04b_finetune_backbone.py:153-157` already shifts logits using `1/sqrt(n)` class weights during training, and `07_tune_logit_bias.py` then adds a second 7-parameter additive vector (`anger: 0.25, disgust: 0.25, fear: 0.25, happiness: 0.5, neutral: 0.0, sadness: 0.0, surprise: 0.0`).
2. **Domain-mismatched & test-leaked tuning set:** `07_tune_logit_bias.py:28-39` optimizes greedy coordinate search on `RAF val (2,457) + FER val (4,307)` — where **`63.7%` is grayscale FER 2013** (with `~1.5%` Disgust and `~19.7%` test near-duplicates) and **`0%` is AffectNet RGB**. Because Disgust is ultra-rare in FER 2013, coordinate search rewards `disgust: +0.25` while leaving `sadness: 0.0`.
3. **Uncontrolled logit scale (zero temperature scaling):** Modern fine-tuned neural networks suffer severe overconfidence / logit-norm inflation (Guo et al., ICML 2017, `arXiv:1706.04599`). In our repo, `outputs/phase2_webcam_top3_logits.csv` shows raw logits spanning `-6` to `+33`, and `outputs/ml/benchmark_report.md:173-180` shows temperature calibration cutting standalone ECE nearly **4×** (`0.0938 → 0.0237`) and log-loss from `0.6991 → 0.5246`. Yet `src/model_loader.py:137-148` applies raw `softmax(logits + logit_bias)` with hardcoded `T = 1.0`. On live webcam frames (`data/webcam_eval/`, `README.md:117-118`), subtle unposed `sadness` and `fear` produce small negative margins against `disgust`, so the `+0.25` `disgust` bias (with `sadness = 0.0`) pushes **`8/9` webcam `sadness`** and **`4/10` webcam `fear`** into `disgust` (`disgust 9/9`, `fear 0/10`, `sadness 1/9`).
4. **Static hyperplane shifting cannot fix entangled representations:** Menon et al. (ICLR 2021) demonstrate that post-hoc logit shifting only translates a linear threshold inside a *fixed* feature space. By contrast, **training-time Logit-Adjusted CE** actively propagates margin gradients into unfrozen ConvNeXt `stages.2/3` and the attention/MLP head, forcing the backbone to separate subtle Fear, Sadness, and Disgust Action Units in embedding space.

**Recommended Calibration Contract (for Ticket #16):**
1. **Train with LA-CE ($\tau \in [0.5, 0.8]$) + label smoothing (`0.05`)** so class-balanced margins are learned directly in representation space; set default `logit_bias = 0` across all 7 classes.
2. **Fit a single scalar Temperature $T > 0$ post-training** (Guo et al., ICML 2017) minimizing NLL on the clean, deduplicated RGB validation split (`RAF val + AffectNet val_clean`; exact solver already exists in `src/ml/postprocess.py:179-210`, `TemperatureScaler`), stored in the checkpoint metadata (`"temperature": T`) and applied in `src/model_loader.py:predict_probs_batch` as `softmax(logits / T)`.
   - **Key property:** Scalar $T$ is strictly order-preserving — it **cannot** flip `argmax` or tilt webcam `fear`/`sadness` into `disgust`, while fixing overconfident `0.999` probabilities so `app/live_fer.py`'s IoU temporal EMA responds smoothly to real expression transitions!
3. **Strict gate on any optional post-hoc offset:** Do *not* run 7-DOF coordinate search (`07_tune_logit_bias.py`) on FER-dominated validation. If a tiny 1-DOF post-hoc prior tuning ($\Delta \tau$, i.e., `logits / T - delta_tau * log(pi)`) is ever evaluated, fit it via nested OOF on clean RGB `RAF val + AffectNet val` and reject it unless it simultaneously improves **both** static `excl_neutral_macro_f1` **and** unseen webcam Fear/Sadness recall without inflating Disgust false positives.

---

## Part 4: Actionable Recommendations & Controlled Ablation Sequence (for #14 & #16)

### Locked Inputs for Ticket #14 (*Dataset Merging & Curation*)
1. **Primary dataset pool:** Curated `RAF-DB (train_dedup) + AffectNet YOLO (CL-cleaned)`, **dropping FER 2013** from default Stage-2 training (keep FER 2013 `test` as external OOD evaluation).
2. **Offline OOF Confident Learning:** Add a reproducible script generating `outputs/affectnet_clean_indices.json` via 5-fold calibrated OOF Confident Learning ($t_j$ per-class thresholds, `prune_by_noise_rate`, max `≤15–20%` per class); never hard-prune RAF-DB `fear` (`285`) or `disgust` (`715`).
3. **FFHQ `neutral` + contaminated RAF `anger` mitigation (without replacing on-disk files):**
   - Downweight/cap HF RAF-DB `neutral` (`w = 0.3–0.5` or `≤1,500` samples/epoch) + keep `aug_preset=domain|full` (`degrade_hires`).
   - Fix `harmonize()` so `crop_fraction=0.7593` never double-crops `>100px` AffectNet YOLO crops (superseded automatically if #13 locks YuNet alignment across all datasets).
   - Run an explicit ablation arm testing cross-dataset OOF downweighting (`w = 0.2`) of HF RAF-DB `anger` samples flagged as high-confidence `neutral` by an AffectNet-trained probe.
4. **Deduplication & canonical validation fix (mandatory hygiene):**
   - Fix `fer_dup_indices.json` filtering on `fer_va` in `scripts/04b_finetune_backbone.py`, `scripts/04_train_head.py`, and `scripts/07_tune_logit_bias.py`.
   - Generate `outputs/affectnet_valid_dup_indices.json` (excluding `cos >= 0.90` vs. all test & train splits).
   - Switch early stopping & calibration to equal-weight RGB validation: `0.5 * RAF_val(excl_neutral_macro_f1) + 0.5 * AffectNet_val_clean(macro_f1)`.

### Locked Inputs for Ticket #16 (*Imbalance Loss, Calibration & Release Gates*)
1. **Primary loss:** Training-time **Logit-Adjusted CE** ($\tau \in \{0.5, 0.7, 1.0\}$, default $\tau = 0.7$) + **label smoothing (`0.05`)**, computed with effective dataset-weighted class priors $\pi_k$; benchmark directly against `1/sqrt(n)` weighted CE + LS `0.05` control.
2. **Sampling:** Instance-balanced within each dataset + source-level weighting ($\alpha_d$); no within-dataset class-balanced oversampling during ConvNeXt backbone fine-tuning.
3. **Calibration:** Replace static `configs/config.yaml` `logit_bias` with `logit_bias = 0` + **scalar Temperature Scaling ($T$)** fit on clean RGB validation (`RAF val + AffectNet val_clean`) and saved in checkpoint metadata.
4. **Release gate guardrails (preventing silent regressions):** Require every promoted checkpoint to report: (a) `RAF-DB test_clean` `excl_neutral_macro_f1`, `fear` & `disgust` F1/Recall; (b) `AffectNet test` 7-class Macro-F1 + `anger`/`fear`/`disgust`/`sadness` Recall (critical sanity check on the HF RAF `anger` anomaly); (c) `FER 2013 test` OOD Macro-F1; (d) `data/webcam_eval/` Macro-F1 + explicit Disgust false-positive cap (e.g., `fear` and `sadness` recall both rising well above `0/10` and `1/9` without collapsing `neutral` or `anger`).

### Recommended Single-Variable Ablation Order (Colab GPU / RTX 4070 Ti)
1. **A0 (Hygiene baseline):** Fix `fer_va` dedup + `AffectNet valid` clean split + equal-weight RGB validation metric (`S_val`); keep current `1/sqrt(n)` CE + LS `0.05`, `logit_bias=0` + scalar $T$.
2. **A1 (Drop FER 2013 + fix AffectNet crop):** Train on `RAF-DB + AffectNet YOLO` only (with FFHQ `neutral` downweighted `0.4` and `crop_fraction=1.0` on AffectNet); compare against A0 on all 4 benchmarks.
3. **A2 (Confident Learning curation):** Apply OOF CL pruning to AffectNet train (`affectnet_clean_indices.json`) + optional sub-arm downweighting HF RAF-DB `anger` calm-face contamination; keep only if `AffectNet test` + `webcam_eval` + `RAF excl_neutral_macro_f1` improve.
4. **A3 (Optional cleaned FER 2013 check):** Add CL-pruned FER 2013 at `w = 0.25`; keep *only* if it beats A2 on RGB benchmarks and webcam.
5. **A4 (Imbalance loss swap):** Swap `1/sqrt(n)` CE for **Logit-Adjusted CE** ($\tau \in \{0.5, 0.7, 1.0\}$) + LS `0.05` + scalar $T$ (and optionally compare against CB-Focal $\gamma=1.0$ on CL-clean data if desired); lock the winning $\tau$.
6. **A5 (Optional EAC check):** Only if overfitting to residual AffectNet noise persists after A2+A4, test adding EAC flip-attention consistency loss.

---

## Primary Sources & References

### Local Codebase Primary Sources (`main` @ `230bd4b`)
- `scripts/04b_finetune_backbone.py` (L107–131: `ConcatDataset` mix, `fer_va` unfiltered bug at L117, `AffectNet valid` omitted; L152–157: `1/sqrt(n)` weights + `--label-smoothing 0.05`).
- `scripts/04_train_head.py` (L147–159: identical `fer_va` unfiltered bug at L157–158).
- `scripts/07_tune_logit_bias.py` (L28–77: greedy coordinate search on unfiltered `RAF val + FER val`, `0%` AffectNet).
- `scripts/02_data_audit.py`, `scripts/02b_near_dup_check.py`, `scripts/02c_fer_dup_check.py`, `scripts/06b_embed_affectnet.py` (deduplication logic & missing cross-checks).
- `scripts/03b_eval_embeddings.py` (L175–196: unweighted 5-fold CV `p_given < 0.1` filter).
- `src/data/dataset.py` (L35–108: `Fer2013FolderDataset` grayscale→RGB; `AffectNetYoloDataset` drops `Contempt` and crops when `bw/bh < 0.95`).
- `src/data/preprocess.py` (L124–189: `harmonize(crop_fraction=0.7593)` and `degrade_hires`; L232–306: `build_train_transform` presets).
- `src/model_loader.py` (L125–148: `get_logit_bias_vector` and `predict_probs_batch` with hardcoded `T=1.0`); `configs/config.yaml` (L16–23: static `logit_bias`).
- `src/ml/postprocess.py` (L179–210: `TemperatureScaler`; L306–388: `PriorLogitAdjuster`).
- Repository empirical artifacts: `outputs/harmonize_report.md`, `outputs/phase3_report.md`, `outputs/phase2_webcam_top3_logits.csv`, `outputs/baseline/test_clean_baseline.txt`, `outputs/baseline/eval_webcam.txt`, `outputs/hard_examples.json`, `outputs/fer_dup_indices.json` (`5,643`), `outputs/affectnet_dup_indices.json` (`1,424`), `outputs/ml/benchmark_report.md`, `outputs/ml/imbalance_study_harmonized.json`, `outputs/non_100x100_grid.png`, `outputs/anger_samples_4x8.png`, `outputs/neutral_samples_4x8.png`, `outputs/sample_grid_7x8.png`, `outputs/anger_pred_neutral.png`, `outputs/fear_hard_examples_4x8.png`, `outputs/disgust_hard_examples_4x8.png`, and `README.md` (L98–119).

### Peer-Reviewed Primary Literature
1. **Li, S., Deng, W., & Du, J. (2017).** *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild.* CVPR 2017. (Introduces RAF-DB, ~40 annotators/image, EM reliability estimation, official 12,271 / 3,068 basic split.)
2. **Mollahosseini, A., Hasani, B., & Mahoor, M. H. (2019).** *AffectNet: A Database for Facial Expression, Valence, and Arousal Computing in the Wild.* IEEE Transactions on Affective Computing (`arXiv:1708.03985`). (Table 6: 60.7% two-annotator categorical agreement over 36,000 dual-annotated images.)
3. **Goodfellow, I. J., Erhan, D., Carrier, P. L., Courville, A., Mirza, M., Hamner, B., et al. (2013).** *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* ICML 2013 Workshop (`arXiv:1307.0414`). (FER 2013 origin, 35,887 `48×48` grayscale images, `65 ± 5%` human accuracy.)
4. **Barsoum, E., Zhang, C., Canton-Ferrer, C., & Zhang, Z. (2016).** *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution.* ACM ICMI 2016 (`arXiv:1608.01041`). (Introduces FER+ 10-annotator relabeling of FER 2013; `fear` drops `5,121 → 813`, `neutral` rises `6,198 → 11,773`.)
5. **Zeng, J., Shan, S., & Chen, X. (2018).** *Facial Expression Recognition with Inconsistently Annotated Datasets.* ECCV 2018 (CVF Open Access). (IPA2LT / LTNet: proves naive multi-dataset FER merging causes negative transfer due to inconsistent annotator biases.)
6. **Li, S., & Deng, W. (2020).** *A Deeper Look at Facial Expression Dataset Bias.* IEEE Transactions on Affective Computing (`arXiv:1904.11150`). (ECAN: proves both marginal and class-conditional $P(y \mid x)$ shift across RAF-DB, AffectNet, and FER 2013.)
7. **Chen, Y., & Joo, J. (2021).** *Understanding and Mitigating Annotation Bias in Facial Expression Recognition.* ICCV 2021 (CVF Open Access). (Quantifies human annotation bias in FER datasets.)
8. **Zeng, D., Lin, Z., Yan, X., Liu, Y., Wang, F., & Tang, B. (2022).** *Face2Exp: Combating Data Biases for Facial Expression Recognition.* CVPR 2022 (CVF Open Access). (Meta-Face2Exp addressing FER class imbalance and data bias.)
9. **Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021).** *Confident Learning: Estimating Uncertainty in Dataset Labels.* Journal of Artificial Intelligence Research (JAIR), 70:1373–1411 (`arXiv:1911.00068`). (Per-class self-confidence threshold $t_j$, confident joint $C_{\tilde{y}, y^*}$, `prune_by_class` / `prune_by_noise_rate`.)
10. **Wang, K., Peng, X., Yang, J., Lu, S., & Qiao, Y. (2020).** *Suppressing Uncertainties for Large-Scale Facial Expression Recognition.* CVPR 2020 (`arXiv:2002.10392`). (Self-Cure Network, SCN.)
11. **Zhang, Y., Wang, C., & Deng, W. (2021).** *Relative Uncertainty Learning for Facial Expression Recognition.* NeurIPS 2021. (RUL: uncertainty-weighted feature mixup.)
12. **Zhang, Y., Wang, C., Ling, X., & Deng, W. (2022).** *Learn From All: Erasing Attention Consistency for Noisy Label Facial Expression Recognition.* ECCV 2022 (`arXiv:2207.10299`). (EAC: random erasing + flip CAM consistency; Table 1 noisy FER benchmarks vs. SCN & RUL.)
13. **Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR 2021 (`arXiv:2007.07314`). (Fisher-consistent training-time LA-CE loss vs. post-hoc logit adjustment.)
14. **Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).** *Class-Balanced Loss Based on Effective Number of Samples.* CVPR 2019 (`arXiv:1901.05555`). (Effective number $E_n = (1-\beta^n)/(1-\beta)$, CB-Focal Loss.)
15. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal Loss for Dense Object Detection.* ICCV 2017 (`arXiv:1708.02002`).
16. **Cao, K., Wei, C., Gaidon, A., Arechiga, N., & Ma, T. (2019).** *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss.* NeurIPS 2019 (`arXiv:1906.07413`). (LDAM $\Delta_j \propto n_j^{-1/4}$ + Deferred Re-Weighting DRW.)
17. **Wang, J., Zhang, W., Zang, Y., Cao, Y., Pang, J., Gong, T., Chen, K., Liu, Z., Loy, C. C., & Lin, D. (2021).** *Seesaw Loss for Long-Tailed Instance Segmentation.* CVPR 2021 (`arXiv:2008.10032`).
18. **Kang, B., Xie, S., Rohrbach, M., Yan, Z., Gordo, A., Feng, J., & Kalantidis, Y. (2020).** *Decoupling Representation and Classifier for Long-Tailed Recognition.* ICLR 2020 (`arXiv:1910.09217`).
19. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017 (`arXiv:1706.04599`). (Scalar temperature scaling for modern neural network ECE/NLL calibration.)
20. **Lukasik, M., Bhojanapalli, S., Menon, A. K., & Kumar, S. (2020).** *Does Label Smoothing Mitigate Label Noise?* ICML 2020 (`arXiv:2003.02819`).
21. **Zhang, Z., & Sabuncu, M. R. (2018).** *Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels.* NeurIPS 2018 (`arXiv:1805.07836`).
22. **Ma, X., Huang, H., Wang, Y., Romano, S., Erfani, S., & Bailey, J. (2020).** *Normalized Loss Functions for Deep Learning with Noisy Labels.* ICML 2020 (`arXiv:2006.13554`). (Analyzes non-robustness of standard CE and Focal Loss under label noise.)
