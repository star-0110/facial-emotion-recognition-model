# PLAN.md: Fixing the FER model (branch `broken-model-1.0`)

Goal: make the live webcam app, `05_predict_image.py` and `eval_webcam.py` run the same model on the same preprocessing, then fix the neutral shortcut, the fear/surprise confusion and the weak face detector, measuring each change on its own.

Data: RAF-DB (Hugging Face) + FER 2013. Hardware: one RTX 4060 laptop, Windows (`.venv\Scripts\python.exe`).

> Note: `.gitignore` in this repo ignores `PLAN.md` and `plan.md`. Rename it (for example `docs/FIX_PLAN.md`) if you want it committed.

## How to use this plan

- Do the phases in order. Each phase has an **exit check**; don't start the next phase until it passes.
- One phase = one git branch or commit group, so you can tell which change helped and which hurt.
- Record numbers in the **Results log** at the bottom after every phase.
- Targets marked *(proposed)* are starting points, not facts. Adjust them once you see Phase 0 baselines.

## Findings this plan is based on

| # | Problem | Where | Phase |
|---|---|---|---|
| 1 | `eval_webcam.py` loads `outputs/head/best.pt` only, skips `neutral_logit_offset`, uses margin 0.10 (live uses 0.15) | `scripts/eval_webcam.py` L57, L80-104 | 1 |
| 2 | Head built in 3 places; dropout 0.3 and `hidden_dim=256` hardcoded | `04_train_head.py`, `model_loader.py` (`load_head`, `load_fer_models`) | 1 |
| 3 | `03b_eval_embeddings.py` always uses the full test set (no clean-test filtering at all) | `scripts/03b_eval_embeddings.py` | 1 |
| 4 | Crop margin doesn't match training data: RAF 100x100 faces fill ~89% of width; margin 0.15 gives ~77%, 0.10 gives ~83% | `harmonize_report.md`, `live_fer.py`, `05_predict_image.py`, `eval_webcam.py`, `_tightface_harmonize` | 2 |
| 5 | Neutral shortcut: all RAF neutral train images are hi-res FFHQ portraits; `_degrade_hires()` exists but `04b`'s train transform never calls it | `preprocess.py`, `04b_finetune_backbone.py` | 3 |
| 6 | Test neutral recall (0.99) is inflated by the same shortcut, so RAF test can't reveal it | `outputs/phase3_report.md` | 2, 3 |
| 7 | Class imbalance (fear 285, disgust 715 in RAF-DB); full inverse-frequency weights are harsh | `04_train_head.py`, `04b_finetune_backbone.py` | 3 |
| 8 | Fear is read as surprise on the webcam (surprise 8.01 over fear) | model + data | 4 |
| 9 | Haar cascade drops tilted or dim faces (35% detection on RAF 100x100) | `preprocess.py::detect_faces` | 5 |
| 10 | FER 2013 never checked for near-duplicates against RAF-DB test or its own test | `02b_near_dup_check.py` covers RAF train vs RAF test only | 2 |

---

## Phase 0: Baseline and data capture (no code changes)

**Why:** you can't tell whether a fix worked without "before" numbers and a held-out webcam set.

Tasks
1. `git checkout -b fix/phase-0-baseline` from `broken-model-1.0`.
2. Run and save the output of each of these into `outputs/baseline/`:
   - `scripts/eval_webcam.py` (currently 1/8 on your photos)
   - `scripts/04_train_head.py --include-fer2013` metrics (test_clean per-class recall)
   - `scripts/04b_finetune_backbone.py` test_clean metrics, if a fine-tuned checkpoint exists
3. Capture webcam photos with `scripts/capture_webcam_eval.py`. Current state: `data/webcam_eval/` has 8 photos (1 each of fear, surprise, neutral, plus others), so capture a fresh session for `data/webcam_calib/` and expand `data/webcam_eval/` to at least 8 per key class:
   - 10-15 each of **fear, surprise, neutral**; 5+ each of the other four classes.
   - Vary lighting, distance and head tilt. Use more than one background.
   - Be honest about what each expression is. A fake "fear" face teaches the wrong thing.
4. **Split the captures into two sets and never mix them:**
   - `data/webcam_eval/` = holdout, used only for measuring.
   - `data/webcam_calib/` = used for calibration or training in Phase 4. Create the same 7 class folders.
   - Rule of thumb: about 60% calibration, 40% holdout, split by session (different lighting or day), not by random frame, because consecutive frames are near-duplicates.

Exit check
- Baseline numbers saved. Holdout has at least 8 images for each of fear, surprise, neutral.

---

## Phase 1: Code-only fixes (no retraining, no new data)

**Why:** these remove bugs that make every later measurement untrustworthy. They are quick and low-risk.

Tasks
1. **Single head builder** in `src/model_loader.py`:
   ```python
   def build_head(arch: str, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3) -> nn.Module: ...
   ```
   - Call it from `load_head()`, `load_fer_models()` and `04_train_head.py`. Delete the three duplicate blocks.
   - Read `hidden_dim` and `dropout` from the checkpoint; save `dropout` in new checkpoints (default 0.3 when missing, so old checkpoints still load).
2. **One shared config for crop margin:** add `crop_margin: 0.15` (keep today's value for now) to `configs/config.yaml`. Read it in `live_fer.py`, `05_predict_image.py`, `eval_webcam.py` and `_tightface_harmonize`.
3. **Rewrite `eval_webcam.py` lines 64-104** to use `load_fer_models(cfg, out_dir)`, apply `neutral_logit_offset`, and use `cfg["crop_margin"]`. Use the backbone + head from the loader so it picks `finetuned/best.pt` when present. Print per-class recall and a confusion matrix, not just overall accuracy.
4. **Clean test in `03b_eval_embeddings.py`:** evaluate on `outputs/test_clean_indices.json` by default; add `--full-test` for the old behaviour.
5. **Tests** in `tests/test_pipeline.py`:
   - head round-trip: build, save, `load_head` gives identical outputs;
   - old checkpoint (no `dropout` key) still loads;
   - **parity test:** the same image through the `live_fer` path, the `05_predict_image` path and the `eval_webcam` path gives the same probabilities (within 1e-3).

Exit check
- `python -m unittest tests.test_pipeline` passes (including parity).
- `eval_webcam.py` now matches `05_predict_image.py` on every holdout image.
- Net code change is negative (about -40 lines expected).

---

## Phase 2: Measure before retraining

**Why:** the margin and the neutral offset are being guessed. Measure them on the holdout set first.

Tasks
1. **Margin sweep:** add `--margin` (or `--sweep-margin 0.0 0.05 0.10 0.15`) to `eval_webcam.py`. Report accuracy, per-class recall and mean neutral logit for each margin. Expected sweet spot is near 0.05-0.10 *(hypothesis from the 89% face-width figure; the data decides)*.
2. **Offset sweep:** same script, sweep `neutral_logit_offset` in steps (for example 0, -2.5, -5, -7.5, -10). Plot neutral-vs-anger/sadness recall vs offset. If no value gives a sane balance, that confirms the shortcut needs a data fix (Phase 3).
3. **Per-class logit dump:** save top-3 logits for each holdout image to CSV. Look especially at the fear images (which classes beat fear, and by how much).
4. **FER 2013 benchmark:** run the current model on `FER 2013 data/test` (N=7,178) and record per-class recall. This is the neutral check RAF-DB test can't give.
5. **FER 2013 near-duplicate check:** extend `02b_near_dup_check.py` or write `02c_fer_dup_check.py`: cosine >= 0.90 between (FER train vs FER test) and (FER train vs RAF test). Save the indices to drop to `outputs/fer_dup_indices.json`.

Exit check
- A margin value is chosen and written to `config.yaml`.
- You know whether a single offset can ever work. FER 2013 baseline and dup counts are recorded.

---

## Phase 3: Retrain without the neutral shortcut

**Why:** the model must stop recognizing "FFHQ-looking image" as "neutral". This is the root-cause fix; the offset is only a band-aid.

Tasks
1. **Degrade the FFHQ neutrals during training:** in `04b_finetune_backbone.py::build_train_transform`, call the degrade function as the first step before `harmonize`. Make it a public name (`degrade_hires`) in `preprocess.py`.
2. **Same augmentation for every class** so the style cue disappears from all of them: random down-up scaling (48-100 px), JPEG 20-70, blur, random grayscale p about 0.3 (FER 2013 is grayscale), brightness/contrast jitter. Today `_degrade_hires()` returns early when `size == (100, 100)`, so only the FFHQ neutrals would be degraded, which is the wrong end state. Remove that early return (or add a `degrade_all=True` argument) so the 100x100 classes and FER 2013 get the same blur/JPEG/grayscale treatment. Keep the early return in `harmonize()` itself (it only skips the center-crop). This changes the `degraded` mode too, so re-extract `outputs/embeddings/degraded/` before using it in task 3.
3. **Head-only path (cheap, no GPU fine-tuning):** `outputs/embeddings/degraded/` already exists. Add a `--mode` flag to `04_train_head.py` (it hardcodes `embeddings/harmonized`) and train on `degraded`. Compare with the current head on the holdout set.
4. **Rebalance:**
   - replace full inverse-frequency weights with `1/sqrt(count)` weights, or use `WeightedRandomSampler`;
   - add `label_smoothing=0.1` to `CrossEntropyLoss`;
   - optionally cap RAF neutral at about 500-1000 images and rely on FER 2013 neutral (4,965) for the rest.
5. **Use FER 2013 with the dup list:** train with `--include-fer2013`, dropping indices from `outputs/fer_dup_indices.json`.
6. **Fine-tune** (`04b_finetune_backbone.py`) with the above, saving to `outputs/finetuned/best.pt`. Early-stop on val macro-F1, not accuracy.
7. **Re-evaluate everything** with the Phase 1 scripts: RAF test_clean, FER 2013 test, webcam holdout. Report per-class recall.

Exit checks *(proposed)*
- `neutral_logit_offset` can be set to 0 (or within about +/-2) without relaxed faces collapsing to anger and without neutral masking real emotions on the holdout set.
- RAF test_clean neutral recall may drop; that is expected and honest. FER 2013 test neutral recall should not drop sharply.
- Overall test_clean macro-F1 within about 2 points of baseline.

---

## Phase 4: Fix fear vs surprise (calibration on your own captures)

**Why:** wide-eyed fear and surprise overlap heavily on a webcam, and FER 2013 fear labels are noisy. A small amount of in-domain data helps, but it must be tested on photos the model never saw.

Tasks
1. **Per-class logit adjustment** instead of one neutral offset: add a `logit_bias:` map to `config.yaml` (class name to float) and apply it in a single shared function used by the live app, predict and eval scripts. Start from `-tau * log(prior_c)` with tau of about 0.5-1, then tune on `data/webcam_calib/` only.
2. **Few-shot head tuning:** fine-tune only the MLP head on `data/webcam_calib/` mixed with about 80% RAF-DB/FER 2013 embeddings. Use a low learning rate (for example 1e-4), few epochs, and early stopping on a validation split of the mixed data.
3. **Evaluate on `data/webcam_eval/` (holdout) only.** Report fear recall, surprise recall and the fear-surprise confusion count, before and after.
4. **Collect more data if needed:** if fear is still below target, capture another session (new lighting or background), not more frames from the same session.
5. Accept some residual fear/surprise confusion; document it in the README instead of over-fitting to a handful of photos.

Exit checks *(proposed)*
- Fear is the top prediction on at least half of the holdout fear photos, with no collapse of surprise recall.
- No class that worked before Phase 4 drops by more than about 10 points on the holdout set.

---

## Phase 5: Better face detector (YuNet)

**Why:** Haar drops tilted, turned and dim faces, so the live box flickers to "No face detected". This goes last so its effect is measured separately.

Tasks
1. Get `face_detection_yunet_2023mar.onnx` (about 230 KB; it needs a one-file download, so check the source and license first). Put it in `models/` (git-ignored if you prefer) and add the path to `config.yaml`.
2. Rewrite `detect_faces()` in `preprocess.py` to use `cv2.FaceDetectorYN.create(...)`; set the input size for each frame; keep the Haar cascade as an automatic fallback if the `.onnx` file is missing. Keep the same return type `(x, y, w, h)` so callers don't change.
3. Check detection rate on `data/webcam_eval/` (and a sample of RAF 100x100) vs Haar. Test tilted and dim captures specifically.
4. **YuNet boxes are not the same size as Haar boxes**, so **redo the margin sweep** from Phase 2 and update `crop_margin`.
5. Optional later step: align faces by the eye line using YuNet landmarks. Only try this after everything else is stable.
6. If you change the detector, re-extract the `tightface` embeddings (if you still use that mode) so training and serving use the same detector.

Exit checks
- Detection rate on the holdout is at least as good as Haar (and better on tilted and low-light photos).
- Holdout accuracy has not dropped after re-tuning the margin; the live app no longer flickers on small head turns.

---

## Phase 6: Final verification and documentation

Tasks
1. Re-run the whole evaluation set: RAF test_clean, FER 2013 test (deduplicated), webcam holdout. Fill in the Results log below.
2. Run the live app for a few minutes in different lighting, and test each expression. Note any class that still fails.
3. Update `README.md`: the pipeline (detector, margin, harmonize), the config keys, known limits (fear/surprise, lighting), and how to re-run each script.
4. Remove dead config (`neutral_logit_offset` if it is now 0) or leave it documented.
5. Tag the result (for example `v1.1`).

---

## Results log (fill in as you go)

| Phase | Webcam holdout acc | Fear recall | Surprise recall | Neutral recall | RAF test_clean macro-F1 | FER 2013 test acc | Settings (margin, offset) |
|---|---|---|---|---|---|---|---|
| 0 baseline | 1/8 | | | | | | 0.15, -10.0 |
| 1 code fixes | | | | | | | |
| 2 sweeps | | | | | | | |
| 3 retrain | | | | | | | |
| 4 calibration | | | | | | | |
| 5 YuNet | 0.5000 (27/54) | 0.0 (0/10) | 0.8333 (5/6) | 0.8000 (4/5) | 0.8476 | 0.7112 | margin 0.10, logit_bias |
| 6 Focal + aligned + ML | *(not re-run)* | 0.6462 (DL) / 0.7385 (ML) | 0.8095 (DL) / 0.8061 (ML) | 0.9932 (DL) / 0.9966 (ML) | 0.8143 (DL) / 0.8197 (ML) | — | aligned, gamma=2.0, neu_cap=1000 |

## Rules to keep the numbers honest

- Never train on `data/webcam_eval/` or on any test split.
- Change one thing per phase, and re-measure.
- Quote per-class recall and the confusion matrix, not just overall accuracy.
- Split webcam photos by session, not by random frame.
- If a fix improves one number but breaks another, write it down in the log instead of hiding it.

## Not checked yet

- I did not run any script; the weights, datasets and webcam photos are not in the repo. The phase targets above are proposals.
- `scripts/02_data_audit.py` and the `dinov3 source code/` folder (read-only upstream) were not reviewed.
- Whether the `tightface` embeddings in `outputs/embeddings/` used margin 0.10 (the code says so) is inferred, not verified.
