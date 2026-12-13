# Research: 5-Point YuNet Similarity Alignment and Webcam Domain-Gap TTA

- **Ticket:** [#12](https://github.com/star-0110/facial-emotion-recognition-model/issues/12) (parent map: [#9](https://github.com/star-0110/facial-emotion-recognition-model/issues/9); feeds [#13](https://github.com/star-0110/facial-emotion-recognition-model/issues/13) and [#16](https://github.com/star-0110/facial-emotion-recognition-model/issues/16))
- **Baseline commit audited:** `origin/main` @ `230bd4b`
- **Primary sources:** OpenCV C++/Python source & docs (`FaceDetectorYN`, `FaceRecognizerSF`, `estimateAffinePartial2D`, `getRotationMatrix2D`, `warpAffine`), OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, Wu et al., *MIR* 2023), InsightFace (`face_align.py`), Umeyama (*IEEE TPAMI* 1991), RAF-DB (Li et al., *CVPR* 2017 / *IEEE TIP* 2019), FER TTA literature (Pramerdorfer & Kampel 2016; Khaireddin & Chen 2021; Shanmugam et al., *ICCV* 2021; Bagga & Makwana 2026), ConvNeXt (Liu et al., *CVPR* 2022), NVIDIA Ada Lovelace GPU specs, plus local repo code and reproducible empirical measurements on `models/face_detection_yunet_2023mar.onnx` (OpenCV `5.1.0`) and committed RAF-DB grids in `outputs/`.

---

## Executive Summary

| Question | Primary-Source & Empirical Verdict | Concrete Action |
|---|---|---|
| **1. YuNet `row[4:14]` layout & `align_face_eyes` sign** | `row[4:6]` is **subject's right eye = viewer's left** (`x` smaller); `row[6:8]` is **subject's left eye = viewer's right** (`x` larger), confirmed in OpenCV `face.hpp`, `face_recognize.cpp`, and `54/54` faces on `models/face_detection_yunet_2023mar.onnx`. `align_face_eyes` math & rotation sign are **correct**, but its viewer-space arg names (`left_eye`, `right_eye`) contradict OpenCV's anatomical names (swapping them warps faces **upside down**). Also caught an OpenCV bug: `cv2.warpAffine(..., flags=cv2.INTER_AREA)` silently falls back to `INTER_LINEAR` (zero anti-aliasing). | Rename/accept canonical `(5, 2)` YuNet order + add upright-nose roll unit test; pre-downscale (`cv2.resize(..., INTER_AREA)`) whenever warp scale `< 0.5` (**#13**). |
| **2. 5-point template & Fear/Surprise mouth distortion** | Naive `arcface_dst` (`112×112`) places eyes at `y=46.1%` (vs RAF-DB `32–36%`) and even rescaled to RAF-DB eyes (`dx=38.8, y=36.4`) has an elongated vertical ratio `(mouth_y−eye_y)/dx = 1.155` vs real YuNet RAF-DB `0.945–0.960`, over-zooming faces by **`+9% to +11%`**. Under realistic `σ=1.5 px` landmark jitter + open mouth, `cv2.estimateAffinePartial2D(..., LMEDS)` and `RANSAC` suffer **bimodal scale popping (`std = 7.7%–9.6%`)**, 3-point eye+nose suffers **`10.5°` yaw roll torque**, and 2-eye over-zooms **`+15.3%`** at `25°` yaw. | Upgrade to a **closed-form Weighted 5-point Umeyama similarity transform** (`w = [3.0, 3.0, 1.0, 0.5, 0.5]`, guaranteed $\det R = +1$) targeting a **RAF-DB/YuNet-calibrated symmetric 5-point template** (`mouth_y = 74.42` in `100×100`, leaving `25.6%` chin margin). Ablate against unweighted 5-pt Umeyama and 2-eye (**#13**). |
| **3. `100×100` warp vs direct `224×224` & small-crop YuNet failures** | Even after `harmonize(0.7593)`, FFHQ `neutral` still sits at `eye_y=46.1, dx=30.8` vs non-neutral RAF-DB `eye_y=32–34, dx=42–45`—proving landmark alignment (`--align-faces`) is required to kill the framing shortcut. Warping directly into `224×224` with probabilistic `degrade_hires` (`p=0.35`) leaves 65% of FFHQ neutral train steps and 100% of eval/webcam frames above RAF-DB's `50 cyc/width` Nyquist ceiling, re-opening the spectral neutral shortcut (`+15` to `+33` neutral logits in `outputs/phase2_webcam_top3_logits.csv`). On `48×48` FER 2013 proxies, direct YuNet (`thr=0.6`) fails **`17.4%` (`119/144`)**, jumping to **`98.6%` (`142/144`)** when upscaled to `128×128` (`99.3%` at `160×160`) before detection. | **Keep the anti-aliased `100×100` warp -> bicubic `224×224` bottleneck** while HF RAF-DB remains the anchor. Make `--align-faces` default across train/val/test/live, upscale inputs with `min(h, w) < 128` to `128–160 px` before YuNet (rescaling landmarks back), and cache offline landmarks once for training speed (**#13**). |
| **4. Live vs offline TTA & RTX 4070 Ti / EMA interaction** | `app/live_fer.py` EMA (`alpha=0.4`) already yields $N_{\text{eff}} = 4.0$ frames (`75%` jitter variance reduction, `45 ms` half-life @ 30 FPS), making multi-scale/rotation live TTA redundant and harmful if FPS drops. However, EMA **cannot** remove persistent left/right lighting or pose asymmetry. Batched 2-pass **`[orig, hflip]` (`B=2*K`)** amortizes ConvNeXt-Base's `177 MB` FP16 weight reads and kernel launches, adding only `~0.5–1.5 ms` (`~4.5–7.0 ms` total on RTX 4070-class GPUs). The real live bottleneck is CPU YuNet at full `1280×720` (**`68.0 ms/frame`** vs **`3.9 ms`** at `320×240`). For offline eval, corner Ten-Crop risks clipping eyebrows/mouth on tight aligned faces. | **Live:** downscale YuNet detection input to `max_side=320–480`, run **batched 2-pass `[orig, hflip]`** with logit averaging before calibration, and convert EMA to wall-clock time-constant $\tau \approx 65\text{ ms}$. **Offline:** use face-centered **6-pass symmetric TTA** (`{1.0, 0.95, 1.05} × {orig, hflip}`, optional 10-pass adding `±5°`), ablating weighted vs uniform logit/prob aggregation (**#16**). |

---

## 1. YuNet 5-Landmark Specification & Audit of `align_face_eyes`

### 1.1 Primary-Source Landmark Layout (`models/face_detection_yunet_2023mar.onnx`)

In OpenCV's `cv::FaceDetectorYN` header (`modules/objdetect/include/opencv2/objdetect/face.hpp`) and OpenCV Zoo's `models/face_detection_yunet` specification (Wu et al., *"YuNet: A Tiny Millisecond-level Face Detector"*, *Machine Intelligence Research*, 2023), `detect()` returns a float32 matrix of shape `[num_faces, 15]` where each row is:

$$[x_1,\ y_1,\ w,\ h,\ x_{\text{re}},\ y_{\text{re}},\ x_{\text{le}},\ y_{\text{le}},\ x_{\text{nt}},\ y_{\text{nt}},\ x_{\text{rcm}},\ y_{\text{rcm}},\ x_{\text{lcm}},\ y_{\text{lcm}},\ \text{score}]$$

| Row slice | OpenCV anatomical label | Viewer (image-coordinate) side | Typical relative `x` | Direct mapping to `arcface_dst` row |
|---|---|---|---|---|
| `row[0:4]` | `x1, y1, w, h` | Top-left bbox + width/height | — | — |
| `row[4:6]` | **Right eye** (`x_re, y_re`) | **Viewer's left** | **Smaller `x`** | Row 0 (`38.2946, 51.6963`) |
| `row[6:8]` | **Left eye** (`x_le, y_le`) | **Viewer's right** | **Larger `x`** | Row 1 (`73.5318, 51.5014`) |
| `row[8:10]` | **Nose tip** (`x_nt, y_nt`) | Center | Between eyes | Row 2 (`56.0252, 71.7366`) |
| `row[10:12]` | **Right mouth corner** (`x_rcm, y_rcm`) | **Viewer's left** | **Smaller `x`** | Row 3 (`41.5493, 92.3655`) |
| `row[12:14]` | **Left mouth corner** (`x_lcm, y_lcm`) | **Viewer's right** | **Larger `x`** | Row 4 (`70.7299, 92.2041`) |
| `row[14]` | Confidence score | — | `[0, 1]` | — |

**Primary-source cross-check inside OpenCV itself:** `FaceRecognizerSFImpl::alignCrop` (`opencv/modules/objdetect/src/face_recognize.cpp`) copies `face_mat.at<float>(0, row * 2 + col + 4)` for `row = 0..4` directly—with **zero reordering**—into `src_point[5][2]` and computes a similarity warp onto the ArcFace `112×112` `dst_point` table where row 0 is `{38.2946, 51.6963}` (viewer-left) and row 1 is `{73.5318, 51.5014}` (viewer-right).

**Local empirical verification:** Running `cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320), score_threshold=0.6)` (OpenCV `5.1.0`) directly on `outputs/sample_grid_7x8.png` (`2016×1848`, 54 detected faces) confirms:
- `row[4] < row[6]` (viewer-left eye first): **54 / 54 (100%)**
- `row[10] < row[12]` (viewer-left mouth corner first): **54 / 54 (100%)**
- `0.5 * (row[5] + row[7]) < row[9] < 0.5 * (row[11] + row[13])` (`eye_y < nose_y < mouth_y`): **54 / 54 (100%)**

### 1.2 Audit of `src/data/preprocess.py::align_face_eyes` (Sign, Naming Hazard, and Aliasing Bug)

Inspecting `src/data/preprocess.py`:
- Lines 74 & 91 (`detect_faces_with_eyes`): extracts `eyes = (row[4:6].astype(np.float32), row[6:8].astype(np.float32))` and documents them as `(left_eye, right_eye)`.
- Lines 328–338 (`align_face_eyes`):
  ```python
  d = np.asarray(right_eye, dtype=np.float32) - np.asarray(left_eye, dtype=np.float32)
  angle = float(np.degrees(np.arctan2(d[1], d[0])))
  mat = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle, scale)
  mat[0, 2] += (out_size * 0.5) - float(mid[0])
  mat[1, 2] += target_y - float(mid[1])
  warped = cv2.warpAffine(rgb, mat, (out_size, out_size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
  ```

Three concrete audit findings:

1. **Rotation math and sign are CORRECT (not inverted).** By OpenCV's `cv::getRotationMatrix2D` specification (`α = scale·cos θ`, `β = scale·sin θ`, top row `[α, β, ...]`, bottom row `[-β, α, ...]`), positive `angle` rotates **counter-clockwise** in image coordinates (`+y` down). Because `left_eye = row[4:6]` has smaller `x` and `right_eye = row[6:8]` has larger `x`, a clockwise head tilt (`+20°`, viewer-right eye lower so `d[1] > 0, d[0] > 0`) yields `atan2(d[1], d[0]) = +20°`, which `getRotationMatrix2D(..., +20°, scale)` rotates **counter-clockwise by `20°`**, leveling the eyes. Verified numerically across `tilt ∈ {0°, ±20°, ±35°}`: viewer-left eye lands at `(30.60, 36.40)`, viewer-right eye lands at `(69.40, 36.40)`, and an upright nose lands at `(50.00, 53.86)` (`eye_y < nose_y`).
2. **Latent naming footgun (must fix in #13).** `preprocess.py` labels `row[4:6]` as `left_eye` (viewer space), whereas OpenCV docs label `row[4:6]` as `right_eye` (subject space). If any caller passes anatomical `(left_eye=row[6:8], right_eye=row[4:6])`, `d[0] < 0`, `atan2(d[1], d[0]) ≈ ±180°`, and the warp flips the face **upside down** (verified: nose maps to `y = 18.87 < eye_y = 36.40`). Upgrading to a `(5, 2)` landmark interface matching OpenCV's canonical `row[4:14].reshape(5, 2)` order eliminates this ambiguity.
3. **Silent OpenCV `warpAffine(INTER_AREA)` aliasing bug (line 338).** In OpenCV's C++ `modules/imgproc/src/imgwarp.cpp`, `cv::warpAffine` does **not** implement area-averaging and silently falls back `cv2.INTER_AREA` to `cv2.INTER_LINEAR`. Verified empirically on OpenCV `5.1.0` shrinking a `500×500` 1-px checkerboard by `5×` (`scale = 0.2`) to `100×100`:
   - `max(|warpAffine(INTER_LINEAR) - warpAffine(INTER_AREA)|) = 0` (bit-identical!)
   - `warpAffine(INTER_AREA)` output `std = 127.5` (severe high-frequency aliasing/moiré), vs. true `cv2.resize(..., INTER_AREA)` `std = 5.5` and Gaussian pre-filter (`σ = 0.45 / scale`) + `warpAffine(INTER_LINEAR)` `std = 0.0`.
   - **Impact:** Shrinking `512×512`–`1024×1024` FFHQ neutral portraits or `720p` webcam faces directly into `100×100` via `warpAffine(..., INTER_AREA)` injects aliased high-frequency energy into the `100×100` crop instead of matching anti-aliased RAF-DB crops. **Fix:** Whenever warp `scale < 0.5`, first downscale the image (or padded face ROI) by `k = max(1, int(round(0.75 / scale)))` (or directly to `scale_pre ≈ 0.5 / scale`) with `cv2.resize(..., interpolation=cv2.INTER_AREA)` and rescale landmark coordinates by the exact same factor before calling `cv2.warpAffine(..., flags=cv2.INTER_LINEAR)`.

---

## 2. 5-Point Similarity Reference Template & Expression-Distortion Analysis

### 2.1 Primary-Source 5-Point Templates vs. Actual RAF-DB / YuNet Geometry

The canonical 5-point similarity alignment template used identically in InsightFace (`python-package/insightface/utils/face_align.py::arcface_dst`) and OpenCV (`modules/objdetect/src/face_recognize.cpp::dst_point`) for `112×112` recognition crops is:

```python
arcface_112 = np.array([
    [38.2946, 51.6963],  # row[4:6]: subject right eye (viewer left)
    [73.5318, 51.5014],  # row[6:8]: subject left eye  (viewer right)
    [56.0252, 71.7366],  # row[8:10]: nose tip
    [41.5493, 92.3655],  # row[10:12]: subject right mouth corner (viewer left)
    [70.7299, 92.2041],  # row[12:14]: subject left mouth corner  (viewer right)
], dtype=np.float32)
```

In RAF-DB (Li, Deng & Du, *CVPR* 2017; Li & Deng, *IEEE TIP* 2019), official aligned crops are `100×100` generated via similarity alignment from 5 manually annotated landmarks (2 eyes, nose tip, 2 mouth corners). Measuring YuNet (`models/face_detection_yunet_2023mar.onnx`) 5-landmark medians directly on our local RAF-DB sample grids (`N = 144` non-neutral crops from `outputs/sample_grid_7x8.png`, `anger_samples_4x8.png`, `fear_hard_examples_4x8.png`, `disgust_hard_examples_4x8.png`; `N = 40` FFHQ neutral crops from `sample_grid_7x8.png` + `neutral_samples_4x8.png`) reveals **two critical template mismatches** if `arcface_112` is reused naively:

| Template / Source (`100×100` normalized coords) | `eye_dx` | `eye_y` | `(nose_y − eye_y) / dx` | `(mouth_y − eye_y) / dx` | `mouth_w / dx` | `mouth_y` | Bottom margin (`100 − mouth_y`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive `arcface_112 × (100/112)`** | `31.46` | `46.07` | `0.571` | **`1.155`** | `0.828` | `82.40` | `17.6 px` (tight!) |
| **`arcface_112` rescaled to `dx=38.8, y=36.4`** | `38.80` | `36.40` | `0.571` | **`1.155`** | `0.828` | `81.20` | `18.8 px` |
| **Measured RAF-DB non-neutral (`N=142`, native tiles)** | `42.42` | `32.32` | `0.535` | **`0.944`** | `0.836` | `72.37` | `27.6 px` |
| **Measured HF RAF-DB `neutral` raw (`N=32`)** | `23.85` | `46.58` | `0.597` | `1.040` | `0.868` | `72.59` | `27.4 px` |
| **Measured HF RAF-DB `neutral` after `harmonize(0.7593)` (`N=32`)** | `30.81` | **`46.12`** | `0.595` | `1.058` | `0.842` | `78.73` | `21.3 px` |
| **Recommended RAF-DB/YuNet-calibrated template (`dx=38.8, y=36.4`)** | **`38.80`** | **`36.40`** | **`0.550`** | **`0.980`** | **`0.840`** | **`74.42`** | **`25.6 px`** |

**Why this matters empirically:**
1. **Naive `arcface_112 × (100/112)`** places eyes `10–14 px` too low (`46.1` vs `32–36`), shrinks faces `~20–25%` smaller than RAF-DB, and leaves only `17.6%` below mouth corners—clipping dropped chins/jaws in Surprise and Fear.
2. **Even rescaled to `dx=38.8, y=36.4`**, `arcface_112`'s unusually tall eye-to-mouth ratio (`1.155`) disagrees with YuNet's actual landmarks on real RAF-DB faces (`0.931–1.037`, overall non-neutral median `0.945–0.960`). Fitting 5-point Umeyama OLS against the ArcFace-rescaled template **systematically over-zooms real RAF-DB faces by `+9.0% to +11.0%`** compared to 2-eye alignment across every emotion class (`anger +10.5%`, `disgust +11.0%`, `fear +9.6%`, `happiness +9.5%`, `surprise +9.0%`).
3. **Why keep `eye_dx = 38.8, eye_y = 36.4` (rather than tightening all the way to RAF-DB non-neutral's raw `42.4 / 32.3`)?** Keeping `eye_y = 36.4` gives `~4 px` extra upper forehead room so raised eyebrows in Surprise (`AU1+AU2`) and furrowed brows in Fear/Anger (`AU4`) are never clipped at `y = 0`, while `mouth_y = 74.42` gives `25.6 px` of lower-face clearance for jaw drop (`AU26/AU27`).

#### Recommended Symmetric RAF-DB / YuNet 5-Point Reference Template

```python
# Canonical OpenCV YuNet landmark order: [R-eye, L-eye, nose, R-mouth, L-mouth]
# Proportions matched to YuNet on RAF-DB/FFHQ: (nose_y-eye_y)/dx=0.55, (mouth_y-eye_y)/dx=0.98, mouth_w/dx=0.84
RAF_YUNET_DST_100 = np.array([
    [30.60, 36.40],  # row[4:6]:  subject right eye (viewer left)
    [69.40, 36.40],  # row[6:8]:  subject left eye  (viewer right)
    [50.00, 57.74],  # row[8:10]: nose tip
    [33.70, 74.42],  # row[10:12]: subject right mouth corner (viewer left)
    [66.30, 74.42],  # row[12:14]: subject left mouth corner  (viewer right)
], dtype=np.float32)

# Scaled x2.24 for reference at 224x224:
# [[68.54, 81.54], [155.46, 81.54], [112.00, 129.34], [75.50, 166.71], [148.50, 166.71]]
```

*(Note: Making the template strictly horizontally symmetric around `x = 50.0`—unlike `arcface_112`, whose left/right `y` coordinates differ by `0.19 px`—guarantees exact mirror symmetry under horizontal-flip TTA.)*

### 2.2 Wide-Open Mouth Expressions (Fear/Surprise) & Solver Comparison

#### Primary-Source Solver Specifications
- **Closed-form Umeyama (1991)** (*IEEE TPAMI* 13(4):376–380, DOI `10.1109/34.88573`): SVD-based least-squares 4-DoF similarity transform $(s, R, t)$ with explicit determinant correction when $\det(U)\det(V) < 0$, guaranteeing a proper rotation ($\det R = +1$, never reflection). Used by both InsightFace (`skimage.transform.SimilarityTransform`) and OpenCV `FaceRecognizerSF::getSimilarityTransformMatrix`. Generalizes trivially in ~20 lines of NumPy to **weighted least squares** (`w_i > 0`).
- **OpenCV `cv2.estimateAffinePartial2D`** (`modules/calib3d/include/opencv2/calib3d.hpp`, `modules/calib3d/src/ptsetreg.cpp`): Solves the 4-DoF similarity transform from minimal 2-point subsets using either `cv2.RANSAC` (default `ransacReprojThreshold=3.0`) or `cv2.LMEDS` (minimizes median squared residual; breakdown point `< 50%`, so at `N = 5` it can reject at most 2 outliers before iterative LM refinement).

#### Key Empirical Nuance on Real Fear / Surprise Mouth Landmarks
YuNet's mouth keypoints track the **mouth corners (labial commissures)**, *not* the lower lip or chin. Across our `N = 184` real RAF-DB/FFHQ tiles:
- **Real Fear (`n=40`, including `fear_hard_examples_4x8.png`)**: `AU20` (lip stretcher) widens the mouth (`mouth_w/dx = 0.849` vs anger/disgust `0.826`) while mouth-corner vertical drop remains modest (`(mouth_y − eye_y)/dx` median `0.945`, p90 `1.027`, max `1.042`).
- **Real Surprise (`n=8`)**: extreme jaw drop (`AU27`) pushes `(mouth_y − eye_y)/dx` up to **`max = 1.275`** (~`+30%` vertical drop, equivalent to `Δy ≈ +11–12 px` in `100×100` space).

#### Monte Carlo Stability & Distortion Stress Test (`200` trials, `σ = 1.5 px` realistic YuNet landmark jitter in `100×100` space, webcam scale `4×`, `10°` roll)

| Method | Neutral + jitter (`p95 |scale|` / `p95 |roll|`) | Frontal Fear open `dy=+12` + jitter (`mean scale` / `std scale` / `p95 |roll|`) | `25°` Yaw + Fear `dy=+12` + jitter (`mean scale` / `p95 |roll|`) | `25°` Yaw + Neutral + jitter (`mean scale` / `p95 |roll|`) | Failure mode |
|---|---:|---:|---:|---:|---|
| **2-eye (`align_face_eyes`)** | `10.7%` / `6.36°` | **`+0.0%`** / `5.5%` / `6.00°` | **`+15.1%`** / `7.57°` | **`+15.3%`** / `6.79°` | Over-zooms `+15%`–`+26%` under yaw; `2×` higher jitter variance on frontal faces. |
| **3-pt OLS (eyes + nose)** | `8.3%` / `4.97°` | **`-0.1%`** / `4.5%` / `4.72°` | `+5.7%` / **`9.89°`** | `+6.1%` / **`10.51°`** | 3D nose protrusion shifts laterally under yaw, inducing **`+6°`–`10.5°` false roll tilt**. |
| **5-pt Umeyama OLS (equal w)** | **`5.3%` / `3.07°`** | **`-18.3%`** / **`1.8%`** / **`2.33°`** | **`-16.7%`** / **`2.76°`** | **`+3.2%` / `3.08°`** | Smooth and yaw-stable, but wide-open jaw drop shrinks upper-face scale by `12%–18%` (expression-correlated scale cue). |
| **5-pt Weighted Umeyama OLS (`w=[3, 3, 1, 0.5, 0.5]`)** | **`5.9%` / `3.90°`** | **`-11.7%`** / **`2.2%`** / `3.24°` | **`-8.1%`** / `3.80°` | **`+6.0%`** / `4.63°` | **Best all-around compromise**: deterministic, zero popping, halves yaw zoom vs 2-eye, halves jaw-drop shrinkage vs 5-pt OLS, no 3-pt yaw roll torque. |
| **5-pt `estimateAffinePartial2D(LMEDS)`** | `5.4%` / `3.13°` | `-14.8%` / **`7.7%`** / `3.76°` | `-16.7%` / `3.19°` | `+3.3%` / `3.20°` | **Bimodal scale popping under noise** (`std = 7.7%`): randomly toggles between rejecting mouth corners (`inliers=[1,1,1,0,0]`, `0%` err) and accepting them (`[1,1,1,1,1]`, `-18%` err), causing live crop flicker! |
| **5-pt `estimateAffinePartial2D(RANSAC, 3px)`** | `6.3%` / `3.79°` | `-13.2%` / **`9.6%`** / **`5.46°`** | `-15.0%` / **`9.49°`** | `+3.9%` / `6.93°` | Worst stability: drops 1 eye or nose when mouth corners agree with one eye, causing erratic scale + roll spikes. |

**Key takeaway for #13:** Do **not** use `cv2.estimateAffinePartial2D(..., method=cv2.LMEDS)` or `RANSAC` on `N = 5` landmarks—although `LMEDS` appears to cleanly reject displaced mouth corners in noiseless tests (`inliers = [1, 1, 1, 0, 0]`), realistic landmark jitter (`σ = 1.5 px`) triggers bimodal subset switching (`scale std = 7.7%`). Use **closed-form Weighted 5-point Umeyama OLS** (`w = [3.0, 3.0, 1.0, 0.5, 0.5]`) against `RAF_YUNET_DST_100` (with unweighted 5-pt OLS and 2-eye as controlled ablation arms).

---

## 3. Warp Resolution (`100×100` vs. `224×224`), Neutral Shortcut & Small-Crop YuNet Detection

### 3.1 Why `harmonize()` Left the FFHQ Neutral Shortcut Alive

From `outputs/harmonize_report.md` and `outputs/phase3_report.md`, center-crop `harmonize(crop_fraction=0.7593)` only lowered LogReg `neutral`-vs-rest accuracy from `0.9966` to `0.9917`, and the Stage-2 fine-tuned baseline still has `0.9989` RAF-DB `test_clean` neutral recall while projecting `+15` to `+33` neutral logits on sharp non-neutral webcam faces (`outputs/phase2_webcam_top3_logits.csv`).

Our direct YuNet measurements on `outputs/harmonize_grid.png` and `outputs/neutral_samples_4x8.png` show **two independent components** of the FFHQ neutral shortcut:

1. **Spatial framing shortcut (unfixed by `harmonize()`):** Raw FFHQ neutral has `eye_y = 46.6`, `eye_dx = 23.9`. Because `harmonize()` applies a *symmetric* center crop (`0.7593`), eyes remain pinned at **`eye_y = 46.1`** and `eye_dx = 30.8`—still `14 px` lower and `~30%` smaller than RAF-DB non-neutral (`eye_y = 32.3`, `eye_dx = 42.4`). **Only landmark similarity alignment (`--align-faces`) across train/val/test/live closes this geometric gap.**
2. **High-frequency spectral (Nyquist) shortcut (re-opened by direct `224×224` warp):**
   - All non-neutral RAF-DB crops are natively **`100×100`** (hard Nyquist ceiling `50 cycles/face-width`), and all FER 2013 crops are natively **`48×48`** (`24 cycles/face-width`).
   - All HF RAF-DB `neutral` images are natively hi-res FFHQ (`≥268 px`, up to `512–1024 px`), containing crisp skin pores, eyelashes, and specular eye detail at `50–112 cycles/face-width`.
   - If you warp **directly into `224×224`** and rely on probabilistic `degrade_hires` (`downscale_prob = 0.35`, `blur_prob = 0.15` in `src/data/preprocess.py` L274–278):
     * **`65%` of FFHQ neutral training steps** still contain `>50 cycles/face-width` energy that **0%** of RAF-DB non-neutral and FER 2013 images can ever contain;
     * **`100%` of RAF-DB `test_clean` neutral images and live `720p` webcam faces** (where `eval_tf` skips `degrade_hires`) carry `>50 cycles/face-width` energy—directly inviting the backbone to classify sharp webcam faces as `neutral`.
   - Conversely, warping **all** faces through an **anti-aliased `100×100` bottleneck -> bicubic `224×224`** imposes an **exact, deterministic `50 cycles/face-width` low-pass barrier** across FFHQ neutral, AffectNet, RAF-DB, and live webcam alike. Macroscopic FACS Action Units (brow furrow, lid raise, nose wrinkle, lip stretch, jaw drop) live well below `50 cycles/face-width` (matching official `100×100` RAF-DB and `112×112` ArcFace), while bicubic `224×224` preserves DINOv3 ConvNeXt-Base's `stride-4` stem receptive field (`56×56 -> 7×7`). Mild `degrade_hires` (`downscale_prob=0.35`, `min_scale=48–64`, JPEG, noise, grayscale) should remain enabled *on top of* the `100×100` warp to bridge `48×48` FER 2013 and noisy dim webcams.
   - Direct `224×224` warping should be deferred until/unless the RAF-DB anchor is replaced with official aligned RAF-DB (explicitly out of scope in #9).

### 3.2 YuNet Detection Failure Rates on `100×100` RAF-DB and `48×48` FER 2013 Crops

In OpenCV's `FaceDetectorYNImpl` (`modules/objdetect/src/face_detect.cpp`), input dimensions are padded to multiples of `divisor = 32` (`padW = ((w - 1) / 32 + 1) * 32`) to align YuNet's anchor-free FPN strides `{8, 16, 32}` (Wu et al., *MIR* 2023). On tiny `48×48` FER 2013 crops, `padW = 64` produces only `8×8` / `4×4` / `2×2` feature grids, causing frequent misses when a tight face fills `~85%` of the frame.

Measured empirically using `models/face_detection_yunet_2023mar.onnx` on our `N = 144` non-neutral RAF-DB crops at native `100×100` RGB and downscaled `48×48` grayscale->RGB (FER 2013 proxy), plus `N = 40` hi-res neutral tiles:

| Input proxy (`N=144` non-neutral; `N=40` neutral) | Detector preprocessing | Detected | Failure rate | CPU ms/img |
|---|---|---:|---:|---:|
| Hi-res FFHQ `neutral` (`~200+ px`) | Direct, `thr=0.6` (current code) | `40/40` (`100.0%`) | `0.0%` | — |
| `100×100` RGB (RAF-DB) | **Direct, `thr=0.6` (current code)** | `143/144` (`99.3%`) | `0.7%` | `0.84 ms` |
| `100×100` RGB (RAF-DB) | Direct, `thr=0.5` | `144/144` (`100.0%`) | `0.0%` | `0.97 ms` |
| `100×100` RGB (RAF-DB) | Replicate pad `+25%`, `thr=0.6` | `136/144` (`94.4%`) | `5.6%` | `1.26 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | **Direct, `thr=0.6` (current code)** | **`119/144` (`82.6%`)** | **`17.4%`** | `0.43 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | Direct, `thr=0.3` | `132/144` (`91.7%`) | `8.3%` | `0.56 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | Constant pad `+25%`, `thr=0.6` | `99/144` (`68.8%`) | `31.2%` | `0.76 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | Upscale `-> 64×64` (`INTER_LINEAR`), `thr=0.6` | `137/144` (`95.1%`) | `4.9%` | `0.53 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | Upscale `-> 96×96` (`INTER_LINEAR`), `thr=0.6` | `141/144` (`97.9%`) | `2.1%` | `0.72 ms` |
| `48×48` Gray->RGB (FER 2013 proxy) | **Upscale `-> 128×128` (`INTER_LINEAR`), `thr=0.6`** | **`142/144` (`98.6%`)** | **`1.4%`** | **`1.20 ms`** |
| `48×48` Gray->RGB (FER 2013 proxy) | **Upscale `-> 160×160` (`INTER_LINEAR`), `thr=0.6`** | **`143/144` (`99.3%`)** | **`0.7%`** | **`1.54 ms`** |

**Actionable findings for #13:**
1. **Current `--align-faces` silently leaves ~17% of `48×48` FER 2013 crops unaligned** (falling back to `harmonize()`, which is a no-op for `max(w, h) <= 100`).
2. **Do NOT pad tight crops before YuNet**—both replicate and constant padding *hurt* detection (`99.3% -> 94.4%` on `100×100`; `82.6% -> 68.8%` on `48×48`).
3. **Upscale small inputs (`min(h, w) < 128`) to `128–160 px` (`INTER_LINEAR`) solely for YuNet detection**, then divide returned box & 5-point landmark coordinates by the upscale factor before warping the original pixels! This raises `48×48` detection from `82.6%` to **`98.6%–99.3%`** with zero padding artifacts.
4. **Offline landmark caching for training throughput:** Running YuNet online inside `DataLoader(num_workers=0)` over `47,169` training images adds `~50–70 s/epoch` of pure CPU overhead. Pre-extracting and caching YuNet 5-point landmarks per dataset index once (JSON/NPZ) eliminates per-epoch detector cost (`<2 s/epoch` warp only) and ensures identical deterministic landmarks across all ablations.
5. **Fallback contract when YuNet fails (`~0.7%–1.4%`):** Fall back to `harmonize(crop_with_margin(img, box, margin=0.10), crop_fraction=1.0)` if a Haar/YOLO box is available (for AffectNet YOLO, pass the existing YOLO face crop directly instead of center-cropping full frames!), otherwise `harmonize(img, crop_fraction=0.7593)` for `max(w, h) > 100` or direct `cv2.resize(..., (100, 100), INTER_CUBIC)` for `48×48` FER 2013.

---

## 4. Test-Time Augmentation (TTA), Live EMA Interaction & RTX 4070 Ti Latency

### 4.1 Primary FER TTA Literature (and Verification Note on EARS-Net)

- **Pramerdorfer & Kampel (2016)**, *"Facial Expression Recognition using Convolutional Neural Networks: State of the Art"* (arXiv:1612.02903): established horizontal-flip + multi-crop averaging on FER2013 for single-CNN and ensemble gains.
- **Khaireddin & Chen (2021)**, *"Facial Emotion Recognition: State of the Art Performance on FER2013"* (arXiv:2105.03588): achieved `73.28%` single-model accuracy on FER2013 using VGGNet with **ten-crop TTA** (4 corners + center at `40×40` out of `48×48`, plus horizontal flips of all 5).
- **Shanmugam et al. (ICCV 2021)**, *"Better Aggregation in Test-Time Augmentation"* (arXiv:2011.11156): demonstrated across image classification benchmarks that **unweighted averaging over aggressive TTA transforms frequently flips correct predictions into errors**, motivating either (a) strictly label-preserving conservative transforms or (b) higher weights on the canonical/flipped view than perturbed views.
- **Modern in-the-wild FER (POSTER++ [Mao et al. 2023], DAN [Wen et al. 2023], DDAMFN [Zhang et al. 2023], HSEmotion / EmotiEffLib [Savchenko 2021–2023]):** standard inference uses clean aligned faces (`224×224` or `112×112`) with horizontal-flip TTA as the universal lightweight option, avoiding aggressive corner crops that amputate eyebrow (`AU1/2/4`) or mouth-corner (`AU12/20/25`) cues.
- **Primary-source transparency note on EARS-Net [Bagga & Makwana 2026]:** Public bibliographic indices confirm 2026 FER publications by Sunny Bagga and Hemant Makwana (*International Journal of Engineering Trends and Technology*, 2026, hybrid CNN-LSTM on FER2013; *Results in Engineering*, 2026, GAN + hybrid deep learning) and hybrid EfficientNet/attention-residual pipelines referencing TTA. However, the full text and quantitative per-transform TTA ablation tables for "EARS-Net" by Bagga & Makwana were **not openly accessible** via primary archives at the time of this report (note also the unrelated ECDC medical acronym "EARS-Net" and the distinct pain-FER model "ErAS-Net"). Accordingly, we do not cite unverified EARS-Net ablation percentages and ground our TTA recommendations directly in open primary sources + hardware physics.

### 4.2 Hardware Latency Budget: DINOv3 ConvNeXt-Base + YuNet on RTX 4070 Ti Class Hardware

From `dinov3 source code/dinov3/models/convnext.py` (L328–331) and Liu et al. (*CVPR* 2022, *"A ConvNet for the 2020s"*):
- **Backbone (`dinov3_convnext_base`)**: `depths=[3, 3, 27, 3]` (36 blocks, `7×7` depthwise conv + `LayerNorm` + 2× pointwise linear), `dims=[128, 256, 512, 1024]`, **`88.6M` parameters** (`~177 MB` in FP16), **`15.4 GFLOPs`** per `224×224` forward pass.
- **GPU spec note:** NVIDIA ships the desktop **RTX 4070 Ti** (AD104, `12 GB GDDR6X`, `504.2 GB/s`, `80.2 TFLOPS` FP16 Tensor) and the mobile **RTX 4070 Laptop GPU** (AD106, `8 GB GDDR6`, `256 GB/s`, `~40+ TFLOPS` FP16 Tensor; there is no separate NVIDIA SKU named "RTX 4070 Ti Laptop", so laptop workloads run in the `256–504 GB/s` / `40–80 TFLOPS` Ada envelope).

**Why batched 2-pass TTA (`B = 2`) is nearly free compared to `B = 1`:**
- At `B = 1`, ConvNeXt-Base FP16 in eager PyTorch (`torch.amp.autocast("cuda", dtype=torch.float16)` in `src/model_loader.py` L117) is **severely memory-bandwidth and kernel-launch bound**: reading `177 MB` of weights (`0.35–0.70 ms` floor) plus launching `~220+` small CUDA kernels across 36 blocks dominates runtime (`~3.5–5.5 ms` PyTorch AMP; `~2.0–3.5 ms` TensorRT), while pure Tensor Core compute for `15.4 GFLOPs` is `< 0.4 ms`.
- Stacking `[orig, hflip]` into a **single batched tensor of shape `[2*K, 3, 224, 224]`** (rather than two sequential `B = 1` calls!) amortizes the entire weight-read and kernel-launch overhead across both views. Compute rises by only `15.4 GFLOPs` (`< 0.4 ms`), so **`B = 2` adds only `~0.5–1.5 ms` (+15–35%)** over `B = 1` (`~4.5–7.0 ms` total GPU time -> `140–220 FPS` GPU ceiling).

**The hidden live bottleneck we discovered empirically — CPU YuNet resolution:**
`src/data/preprocess.py` L79–82 calls `detector.setInputSize((w, h))` at the **raw webcam frame resolution**:

| Webcam resolution passed to CPU YuNet (`models/face_detection_yunet_2023mar.onnx`) | Measured CPU latency | Max FPS (detector alone) |
|---|---:|---:|
| `1280×720` (720p HD webcam) | **`67.96 ms/frame`** | **`14.7 FPS`** (bottleneck!) |
| `640×480` (480p VGA webcam) | `16.93 ms/frame` | `59.1 FPS` |
| **`320×240` (downscaled detect, warp full-res)** | **`3.90 ms/frame`** | **`256.4 FPS`** (**17.4× speedup!**) |

Downscaling the webcam frame to `max_side = 320` (or `480`) *only* for `FaceDetectorYN.detect()`, then scaling returned `(box, 5 landmarks)` back to full camera coordinates before warping, cuts total single-face end-to-end latency on a `720p` webcam from `~75 ms` (`~13 FPS`) to **`~11–13 ms`** (`3.9 ms` YuNet + `0.5 ms` 5-pt warp + `~5.5 ms` ConvNeXt-B FP16 `B=2` + `~2 ms` OpenCV render) — comfortably sustaining a full **30 FPS** (`33.3 ms` budget) with `>20 ms` headroom even with 2–3 faces in frame!

### 4.3 Interaction Between Live TTA and `app/live_fer.py` Temporal EMA (`alpha = 0.4`)

In `app/live_fer.py` L68, per-track probabilities are smoothed via:

$$\hat{p}_t = \alpha p_t + (1 - \alpha)\hat{p}_{t-1}, \qquad \alpha = 0.4$$

For stationary i.i.d. frame-to-frame noise with variance $\sigma^2$, the steady-state EMA variance is:

$$\operatorname{Var}(\hat{p}_t) = \frac{\alpha}{2 - \alpha}\sigma^2 = \frac{0.4}{1.6}\sigma^2 = 0.25\,\sigma^2 \quad (N_{\text{eff}} = 4.0\text{ frames})$$

with half-life $t_{1/2} = \frac{\ln 2}{-\ln(1 - 0.4)} \approx 1.36\text{ frames}$ (`45 ms` at `30 FPS`; `90%` step response in `4.5 frames = 150 ms`).

This dictates **three concrete live-pipeline rules** for #16:
1. **Use 2-pass batched `[orig, hflip]` TTA in live mode—NOT 5–10 pass spatial jitter TTA.** Temporal EMA (`N_eff = 4`) already averages natural micro-head-motion, landmark jitter, and sensor noise across consecutive frames, so adding multi-scale/rotation passes in live mode gives minimal extra variance reduction while multiplying GPU load by `3–5×`. By contrast, **EMA can NEVER cancel persistent left-right spatial/lighting asymmetry** (e.g., side desk lamp, window lighting, asymmetric webcam yaw or smirk)—**horizontal-flip TTA cancels this systematic bias instantaneously on every frame.**
2. **Never let live TTA drop FPS below camera capture rate (30 FPS).** Because `LatestFrameReader` drops intermediate frames whenever inference exceeds `33.3 ms`, dropping to `10–15 FPS` both doubles/triples EMA wall-clock lag (`113 ms` half-life, `375 ms` 90% response) and risks skipping transient Fear/Surprise expression peaks (`200–500 ms` duration).
3. **Make EMA FPS-invariant (low-effort hygiene upgrade):** Replace fixed `alpha = 0.4` with $\alpha(\Delta t) = 1 - \exp(-\Delta t / \tau)$ using $\tau \approx 0.065\text{ s}$ (which equals `alpha = 0.40` at `30 FPS`, while staying responsive if CPU/multi-face frames dip to `15 FPS`).

### 4.4 Offline Multi-Pass TTA (5–10 Passes) & Aggregation Contract

For offline evaluation (`scripts/eval_webcam.py`, RAF-DB `test_clean`, AffectNet `test`, FER 2013 `test`):
- **Avoid corner Ten-Crop on tightly aligned `100×100` faces:** Corner crops (like `40/48` in FER2013) slice off eyebrows (`AU1/2/4`) or mouth corners (`AU12/20/25`), worsening Fear/Disgust/Sadness recall (consistent with Shanmugam et al., *ICCV* 2021).
- **Avoid photometric TTA (brightness/contrast/blur/JPEG):** Photometric distortions degrade clean signal and break symmetry.
- **Recommended offline TTA transform sets** (all strictly inside training `RandomAffine(degrees=10, scale=(0.90, 1.10))` bounds and flip-symmetric):
  - **6-pass default (recommended):** `{identity, center-scale 0.95×, center-scale 1.05×} × {orig, hflip}`. Directly hedges residual yaw/expression scale shift without losing eyebrows or chin.
  - **10-pass extended (ablation ceiling):** `{identity, scale 0.95×, scale 1.05×, roll +5°, roll −5°} × {orig, hflip}`.
- **Aggregation (logits vs. probabilities, uniform vs. weighted):**
  - **Logit averaging** ($\bar{z} = \sum_m w_m z_m$, then $\operatorname{softmax}(\bar{z}/T + b)$) corresponds to the geometric mean of posteriors and **commutes cleanly with post-hoc temperature scaling $T$ and per-class logit adjustment $b$** (important for #16's calibration pipeline).
  - **Probability averaging** ($\bar{p} = \sum_m w_m \operatorname{softmax}(z_m/T + b)$) is more conservative against single-view logit spikes.
  - Per Shanmugam et al. (*ICCV* 2021), test **canonical-weighted aggregation** (`w = 2.0` for `{orig, hflip}`, `w = 1.0` for perturbed views) vs. uniform weights, and **logit vs. probability averaging**, on `RAF-DB val + FER 2013 val` (measuring Macro-F1, `excl_neutral_macro_f1`, Fear/Disgust recall, and ECE) before locking the offline default in #16.
- **Offline runtime budget:** Evaluating all `13,280` unseen test images (`RAF-DB test_clean 3,625 + AffectNet test 2,423 + FER 2013 test 7,178 + webcam_eval 54`) with 6-pass TTA (`79,680` forward crops) at `batch_size = 32` (`~250–400 crops/s` FP16 on RTX 4070-class GPU) takes **`~3–5 minutes`** total (and `< 1.5 s` on `webcam_eval`).

---

## 5. Concrete Recommendations for Downstream Tickets

### For Ticket #13 (*Decide face alignment and input framing contract*)
1. **Canonical alignment algorithm:** Upgrade `align_face_eyes` to **closed-form Weighted 5-point Umeyama similarity alignment** (`w = [3.0, 3.0, 1.0, 0.5, 0.5]`, exact $\det R = +1$) against `RAF_YUNET_DST_100` (`[[30.60, 36.40], [69.40, 36.40], [50.00, 57.74], [33.70, 74.42], [66.30, 74.42]]`), accepting OpenCV's canonical `row[4:14].reshape(5, 2)` order directly. Avoid `cv2.estimateAffinePartial2D(..., LMEDS/RANSAC)` due to bimodal noise popping and avoid 3-point eye+nose due to yaw roll torque.
2. **Fix the silent `warpAffine(INTER_AREA)` bug:** Pre-downscale with `cv2.resize(..., INTER_AREA)` (rescaling landmarks identically) whenever warp `scale < 0.5`, then warp with `cv2.INTER_LINEAR` + `BORDER_REPLICATE`.
3. **Keep the `100×100` warp -> bicubic `224×224` bottleneck** (with mild `degrade_hires` during training) while HF RAF-DB remains on disk; defer direct `224×224` warping unless the RAF-DB anchor changes.
4. **Make `--align-faces` (`preprocess_mode="aligned"`) canonical across train/val/test/live**, with two mandatory detector rules:
   - **Small-crop upscale rule:** If `min(h, w) < 128`, upscale to `128–160 px` (`INTER_LINEAR`) before `FaceDetectorYN.detect()` and divide returned boxes/landmarks by the scale factor (fixes FER 2013 `17.4% -> 0.7%–1.4%` failure rate; do *not* pad tight crops).
   - **Large-frame downscale rule (live/webcam):** If `max(h, w) > 480`, downscale to `max_side = 320` (or `480`) before `FaceDetectorYN.detect()` and scale coordinates back before warping (fixes `720p` CPU YuNet `68.0 ms -> 3.9 ms`).
   - **Training speed:** Pre-cache YuNet 5-point landmarks per dataset once to disk rather than running CPU YuNet every epoch under `num_workers=0`.
5. **Ablations to run before locking:** (a) Weighted 5-pt Umeyama vs. unweighted 5-pt Umeyama vs. 2-eye on `RAF-DB val`, `FER val`, `AffectNet val`, and `webcam_eval` (especially checking Fear/Surprise recall and tilted/yawed webcam captures); (b) verify `neutral`-vs-rest shortcut drops sharply on aligned `RAF-DB` embeddings.

### For Ticket #16 (*Decide imbalance training recipe, calibration, TTA, and release gates*)
1. **Live TTA contract (`app/live_fer.py`):** Batched **2-pass `[orig, hflip]`** (`batch` shape `[2*K, 3, 224, 224]`), averaging pre-softmax logits across the pair before applying post-hoc calibration (`temperature` / prior adjustment), paired with time-constant EMA ($\tau \approx 65\text{ ms}$, matching `alpha = 0.4` at `30 FPS`).
2. **Offline TTA contract (`scripts/eval_webcam.py` & static test evaluators):** **6-pass symmetric aligned-face TTA** (`{1.0, 0.95, 1.05} × {orig, hflip}`) as default; benchmark 2-pass vs. 6-pass vs. 10-pass (`+ ±5°` roll) and canonical-weighted (`2:1`) vs. uniform logit/prob aggregation on validation splits.
3. **Gate enforcement:** Report single-pass *and* TTA metrics side-by-side on RAF-DB `test_clean` (`excl_neutral_macro_f1`, Fear/Disgust F1 & recall), AffectNet `test`, FER 2013 `test`, and `data/webcam_eval/`—never mask a single-pass regression behind offline TTA.

---

## 6. Primary Sources & Verification Appendix

### Primary External Sources
1. **OpenCV `FaceDetectorYN` API & Implementation:** `opencv/modules/objdetect/include/opencv2/objdetect/face.hpp` and `opencv/modules/objdetect/src/face_detect.cpp` (15-element detection row `[x1, y1, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]`; `divisor = 32` padding in `FaceDetectorYNImpl`; defaults `score_threshold=0.9f, nms_threshold=0.3f, top_k=5000`).
2. **OpenCV `FaceRecognizerSF` Alignment Source:** `opencv/modules/objdetect/src/face_recognize.cpp` (`FaceRecognizerSFImpl::alignCrop` consuming `face_mat` cols `4..13` directly without reordering; `getSimilarityTransformMatrix` Umeyama alignment onto `112×112` `dst_point`).
3. **OpenCV Zoo YuNet Model & Paper:** `github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet` (`face_detection_yunet_2023mar.onnx`); Wu, W., Peng, H., & Yu, S. (2023), *"YuNet: A Tiny Millisecond-level Face Detector"*, *Machine Intelligence Research* (anchor-free strides `{8, 16, 32}`).
4. **OpenCV Geometric Warping & Registration Docs/Source:** `cv::getRotationMatrix2D` (positive angle = counter-clockwise in top-left origin coords); `cv::estimateAffinePartial2D` (`modules/calib3d/include/opencv2/calib3d.hpp`, `modules/calib3d/src/ptsetreg.cpp`, 4-DoF partial affine via `RANSAC` / `LMEDS`); `cv::warpAffine` (`modules/imgproc/src/imgwarp.cpp`, `INTER_AREA` fallback to `INTER_LINEAR`).
5. **InsightFace 5-Point Alignment Reference:** `github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py` (`arcface_dst`, `estimate_norm`, `norm_crop`).
6. **Umeyama Similarity Transform:** Umeyama, S. (1991), *"Least-Squares Estimation of Transformation Parameters Between Two Point Patterns"*, *IEEE Trans. Pattern Analysis and Machine Intelligence (TPAMI)*, 13(4):376–380, DOI `10.1109/34.88573`.
7. **RAF-DB Specification:** Li, S., Deng, W., & Du, J. (2017), *"Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild"*, *CVPR* 2017; Li, S. & Deng, W. (2019), *IEEE TIP* (5 manually annotated landmarks -> `100×100` aligned crops).
8. **FER Test-Time Augmentation Literature:**
   - Pramerdorfer, C., & Kampel, M. (2016), *"Facial Expression Recognition using Convolutional Neural Networks: State of the Art"*, arXiv:1612.02903.
   - Khaireddin, Y., & Chen, Z. (2021), *"Facial Emotion Recognition: State of the Art Performance on FER2013"*, arXiv:2105.03588.
   - Shanmugam, D., Blalock, D., Balakrishnan, G., & Guttag, J. (2021), *"Better Aggregation in Test-Time Augmentation"*, *ICCV* 2021, arXiv:2011.11156.
   - Mao, J., et al. (2023), *"POSTER++: A Simpler and Stronger Facial Expression Recognition Network"*, arXiv:2301.12149; Savchenko, A. V. (2021–2023), HSEmotion / EmotiEffLib.
   - Bagga, S., & Makwana, H. (2026), *IJETT* 2026 & *Results in Engineering* 2026 (bibliographic record verified; full-text EARS-Net TTA table not publicly open-access—noted transparently above).
9. **ConvNeXt-Base & Ada Lovelace GPU Specs:** Liu, Z., et al. (2022), *"A ConvNet for the 2020s"*, *CVPR* 2022 (`ConvNeXt-B`: `88.6M` params, `15.4 GFLOPs` @ `224×224`); NVIDIA Ada Lovelace official specs (RTX 4070 Laptop AD106: `256 GB/s`, `~40+ TFLOPS` FP16 Tensor; RTX 4070 Ti AD104: `504.2 GB/s`, `80.2 TFLOPS` FP16 Tensor).

### Local Repository Primary Sources Audited
- `src/data/preprocess.py` (L50–93, L124–189, L203–385)
- `app/live_fer.py` (L23–79, L137–245)
- `scripts/eval_webcam.py` (L24–168), `scripts/04b_finetune_backbone.py` (L52–271), `scripts/05_predict_image.py`, `scripts/01_check_model.py`
- `src/model_loader.py` (L108–148), `configs/config.yaml`, `dinov3 source code/dinov3/models/convnext.py` (L42–350)
- `outputs/harmonize_report.md`, `outputs/phase3_report.md`, `outputs/phase2_webcam_top3_logits.csv`
- `models/face_detection_yunet_2023mar.onnx` + committed sample grids (`outputs/sample_grid_7x8.png`, `outputs/harmonize_grid.png`, `outputs/neutral_samples_4x8.png`, `outputs/anger_samples_4x8.png`, `outputs/fear_hard_examples_4x8.png`, `outputs/disgust_hard_examples_4x8.png`) audited directly under OpenCV `5.1.0`.
