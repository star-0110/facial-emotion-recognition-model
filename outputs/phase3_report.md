# Phase 3 Embedding & Baseline Report

## 1. Embedding Verification
- **raw**: train `(16376, 1024)`, test `(4095, 1024)`, NaN/Inf: `0`, train norm mean±std per class: {'anger': '41.62±3.40', 'disgust': '41.20±2.92', 'fear': '40.85±3.20', 'happiness': '41.93±3.40', 'neutral': '43.29±3.41', 'sadness': '42.93±3.72', 'surprise': '41.84±3.44'}
- **harmonized**: train `(16376, 1024)`, test `(4095, 1024)`, NaN/Inf: `0`, train norm mean±std per class: {'anger': '41.62±3.40', 'disgust': '41.20±2.92', 'fear': '40.85±3.20', 'happiness': '41.93±3.40', 'neutral': '43.04±3.06', 'sadness': '42.93±3.72', 'surprise': '41.84±3.44'}

## 2. Baseline Results (Test Split, N=4,095)

| Mode | Model | Accuracy | Macro-F1 | Neutral Recall | Neutral-vs-Rest Acc |
|---|---|---:|---:|---:|---:|
| raw | LogisticRegression | 0.8252 | 0.6907 | 0.9960 | 0.9966 |
| raw | kNN (cosine, k=5) | 0.7101 | 0.5688 | 0.8993 | 0.9670 |
| harmonized | LogisticRegression | 0.8222 | 0.6872 | 0.9899 | 0.9917 |
| harmonized | kNN (cosine, k=5) | 0.6742 | 0.5414 | 0.8077 | 0.9201 |

### Per-Class Recall
- **raw / LogReg:** `{'anger': 0.8125, 'disgust': 0.1914, 'fear': 0.3857, 'happiness': 0.911, 'neutral': 0.996, 'sadness': 0.6838, 'surprise': 0.6575}`
- **raw / kNN-5:** `{'anger': 0.6679, 'disgust': 0.1235, 'fear': 0.4286, 'happiness': 0.8627, 'neutral': 0.8993, 'sadness': 0.5162, 'surprise': 0.3425}`
- **harmonized / LogReg:** `{'anger': 0.8113, 'disgust': 0.1852, 'fear': 0.3857, 'happiness': 0.9126, 'neutral': 0.9899, 'sadness': 0.6762, 'surprise': 0.6514}`
- **harmonized / kNN-5:** `{'anger': 0.6348, 'disgust': 0.1111, 'fear': 0.4286, 'happiness': 0.8536, 'neutral': 0.8077, 'sadness': 0.501, 'surprise': 0.318}`

### Confusion Matrices (rows=true, cols=pred: ['anger', 'disgust', 'fear', 'happiness', 'neutral', 'sadness', 'surprise'])
- **raw / LogReg:** `[[663, 15, 2, 60, 1, 53, 22], [71, 31, 0, 30, 0, 19, 11], [11, 2, 27, 8, 1, 5, 16], [60, 3, 1, 1095, 4, 22, 17], [1, 0, 0, 0, 989, 2, 1], [92, 4, 2, 56, 1, 359, 11], [70, 3, 2, 18, 3, 16, 215]]`
- **harmonized / LogReg:** `[[662, 14, 2, 58, 6, 52, 22], [71, 30, 0, 30, 1, 18, 12], [11, 2, 27, 9, 1, 4, 16], [55, 3, 1, 1097, 9, 21, 16], [5, 0, 0, 1, 983, 2, 2], [94, 4, 2, 56, 3, 355, 11], [73, 3, 2, 17, 4, 15, 213]]`
- **raw / kNN-5:** `[[545, 17, 8, 150, 15, 59, 22], [67, 20, 1, 43, 1, 19, 11], [18, 0, 30, 14, 0, 4, 4], [101, 9, 5, 1037, 7, 29, 14], [40, 2, 1, 50, 893, 6, 1], [107, 13, 2, 105, 5, 271, 22], [88, 17, 7, 68, 7, 28, 112]]`
- **harmonized / kNN-5:** `[[518, 19, 8, 143, 44, 61, 23], [68, 18, 1, 42, 8, 16, 9], [20, 0, 30, 13, 0, 3, 4], [96, 8, 5, 1026, 27, 27, 13], [78, 3, 1, 90, 802, 13, 6], [105, 12, 2, 101, 26, 263, 16], [79, 19, 7, 61, 31, 26, 104]]`

## 3. Answers to Diagnostic Questions
1. **Raw -> Harmonized drop (shortcut measurement):**
   - LogisticRegression: overall accuracy dropped by `+0.0029` (0.8252 -> 0.8222); `neutral` recall dropped by `+0.0060` (0.9960 -> 0.9899).
   - kNN-5: overall accuracy dropped by `+0.0359` (0.7101 -> 0.6742); `neutral` recall dropped by `+0.0916` (0.8993 -> 0.8077).
2. **Neutral-vs-rest accuracy:**
   - `raw`: LogReg `0.9966`, kNN-5 `0.9670`
   - `harmonized`: LogReg `0.9917`, kNN-5 `0.9201`
3. **Nearest train cosine similarity (harmonized test):**
   - Min: `0.2628`, Median: `0.8031`, P95: `0.9278`, P99: `0.9636`, Max: `0.9940`.
   - Pairs >= 0.90: `470`, >= 0.95: `82`.
   - Histogram: `outputs/nearest_train_cos_sim_hist.png`, top 24 pairs: `outputs/nearest_train_24_pairs.png`.
4. **Label-noise candidates (5-fold CV LogReg on harmonized train, `p_given < 0.1`):**
   - Total candidates: `687` / `16376` (`4.20%`)
   - By given class: `{'anger': 67, 'disgust': 209, 'fear': 118, 'happiness': 65, 'neutral': 5, 'sadness': 118, 'surprise': 105}`
   - Saved to `outputs/label_noise_candidates.json` and `outputs/anger_noise_candidates_4x8.png`.
   - t-SNE plot: `outputs/tsne_harmonized.png`.
