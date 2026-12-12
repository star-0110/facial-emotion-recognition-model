# Classical ML vs Deep Learning Benchmark Report (RAF-DB on DINOv3 Embeddings)

---

> **Evaluation Protocol Note:** Classical ML hyperparameter tuning, feature transforms, class-imbalance resampling, ensembling, and OOF post-processing are fit strictly within deduplicated RAF-DB training folds (`N=16,374`), with zero leakage from held-out `test_clean` (`N=3,625`). Reference baselines clearly annotate their evaluation split sizes.

---

## 1. Executive Summary

- **Top 6-Family Benchmark Standalone (CV OOF):** `shrinkage_lda` (`discriminant`, preprocess=`raw`) achieved **Macro-F1 0.7245** (Excl-Neutral Macro-F1 0.6802, Disgust recall 0.4615, Fear recall 0.4982).
- **Best Class-Imbalance Strategy (CV OOF):** `unweighted__adasyn__logit_bias` (`oversampling`, weighting=`unweighted`, sampler=`adasyn`, postprocess=`logit_bias`) reached **Macro-F1 0.7208** (Disgust recall 0.4448, Fear recall 0.4351).
- **Winning Ensemble on Held-Out `test_clean` (`N=3,625`):** `oof_stacking_ensemble` post-processed achieved **Acc 0.8337**, **Macro-F1 0.7433** (+0.0258 vs Stage-1 PyTorch MLP head), -0.0865 vs Stage-2 RAF-DB ConvNeXt (Excl-Neutral Macro-F1 0.7018, Disgust recall 0.4581, Fear recall 0.6000).
- **Winning Standalone on Held-Out `test_clean` (`N=3,625`):** `shrinkage_lda_raw` post-processed achieved **Acc 0.8259**, **Macro-F1 0.7335** (Excl-Neutral Macro-F1 0.6903, Disgust recall 0.4000, Fear recall 0.5385).
- **Recorded Reference Anchors:** Untuned LogReg Macro-F1 `0.6872` (RAF-DB full test (N=4,095)), Stage-1 Frozen PyTorch MLP Macro-F1 `0.7175` (RAF-DB test_clean (N=3,625)), Stage-2 Fine-Tuned ConvNeXt Macro-F1 `0.8298` (RAF-DB test_clean (N=3,625)) to `0.8476` (Multi-Dataset).

---

## 2. Classical ML vs Deep Learning Baselines

| Model / System | Family / Track | Eval Split | 7-Class Acc | 7-Class Macro-F1 | Excl-Neutral Acc | Excl-Neutral Macro-F1 | Disgust Recall | Fear Recall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **oof_stacking_ensemble** (Post-Processed) | ML Ensemble | RAF-DB `test_clean` (N=3,625) | 0.8337 | **0.7433** | 0.7817 | 0.7018 | 0.4581 | 0.6000 |
| **shrinkage_lda_raw** (Post-Processed) | Classical ML Winner | RAF-DB `test_clean` (N=3,625) | 0.8259 | **0.7335** | 0.7715 | 0.6903 | 0.4000 | 0.5385 |
| `shrinkage_lda` (raw) | Discriminant (LDA) (`discriminant`) | 5-Fold CV OOF | 0.8303 | 0.7245 | 0.7750 | 0.6802 | 0.4615 | 0.4982 |
| `calibrated_linear_svc` (l2) | Linear (`linear`) | 5-Fold CV OOF | 0.8378 | 0.7091 | 0.7842 | 0.6624 | 0.2839 | 0.3368 |
| `rbf_svm` (l2_pca) | Kernel (RBF-SVM) (`kernel`) | 5-Fold CV OOF | 0.8123 | 0.6703 | 0.7544 | 0.6213 | 0.1888 | 0.3088 |
| `lightgbm` (l2) | Gradient Boosting (`boosting_ensemble`) | 5-Fold CV OOF | 0.7900 | 0.6317 | 0.7264 | 0.5781 | 0.1217 | 0.2561 |
| `cosine_knn` (l2_svd) | Instance-Based (kNN) (`instance_based`) | 5-Fold CV OOF | 0.6865 | 0.5472 | 0.6235 | 0.5060 | 0.0881 | 0.3404 |
| `random_forest` (l2_svd) | Bagging Trees (`bagging_ensemble`) | 5-Fold CV OOF | 0.7065 | 0.4953 | 0.6268 | 0.4335 | 0.0056 | 0.1088 |
| Untuned LogReg (Harmonized) | Recorded Baseline | RAF-DB full test (N=4,095) | 0.8222 | 0.6872 | — | — | 0.1852 | 0.3857 |
| Stage-1 PyTorch MLP Head (Frozen DINOv3) | DL Reference | RAF-DB test_clean (N=3,625) | 0.8212 | 0.7175 | 0.7664 | 0.6737 | 0.3935 | 0.5077 |
| Stage-2 Fine-Tuned ConvNeXt (RAF-DB) | DL Reference | RAF-DB test_clean (N=3,625) | 0.8960 | 0.8298 | 0.8626 | 0.8015 | 0.7097 | 0.5846 |
| Stage-2 Fine-Tuned ConvNeXt (Multi-Dataset + Logit Bias) | DL Reference | RAF-DB test_clean (N=3,625) | 0.9117 | 0.8476 | — | — | — | 0.6308 |


![Classical ML vs DL Baselines Comparison](figures/model_comparison.png)

---

## 3. Six-Family Classical ML & Dimensionality-Reduction Benchmark (5-Fold CV OOF)

| Model | Family | Preprocess | PCA/SVD k | 7-Class Acc | 7-Class Macro-F1 | Excl-Neutral Macro-F1 | Disgust Recall | Fear Recall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shrinkage_lda` | `discriminant` | `raw` | — | 0.8303 | 0.7245 | 0.6802 | 0.4615 | 0.4982 |
| `shrinkage_lda` | `discriminant` | `l2` | — | 0.8292 | 0.7211 | 0.6764 | 0.4573 | 0.4842 |
| `calibrated_linear_svc` | `linear` | `l2` | — | 0.8378 | 0.7091 | 0.6624 | 0.2839 | 0.3368 |
| `logistic_regression` | `linear` | `l2_pca` | 128 | 0.8063 | 0.6797 | 0.6318 | 0.2797 | 0.3895 |
| `logistic_regression` | `linear` | `l2` | — | 0.8195 | 0.6748 | 0.6255 | 0.1972 | 0.2877 |
| `logistic_regression` | `linear` | `raw` | — | 0.7917 | 0.6708 | 0.6228 | 0.4182 | 0.4386 |
| `rbf_svm` | `kernel` | `l2_pca` | 128 | 0.8123 | 0.6703 | 0.6213 | 0.1888 | 0.3088 |
| `rbf_svm` | `kernel` | `l2_svd` | 128 | 0.8148 | 0.6687 | 0.6182 | 0.1804 | 0.2982 |
| `shrinkage_lda` | `discriminant` | `l2_svd` | 128 | 0.7787 | 0.6532 | 0.6037 | 0.3371 | 0.4807 |
| `shrinkage_lda` | `discriminant` | `l2_pca` | 128 | 0.7771 | 0.6522 | 0.6030 | 0.3329 | 0.4877 |
| `calibrated_linear_svc` | `linear` | `l2_svd` | 128 | 0.8005 | 0.6504 | 0.5970 | 0.1790 | 0.2667 |
| `calibrated_linear_svc` | `linear` | `l2_pca` | 128 | 0.7987 | 0.6467 | 0.5935 | 0.1720 | 0.2561 |
| `logistic_regression` | `linear` | `l2_svd` | 128 | 0.7963 | 0.6430 | 0.5909 | 0.1580 | 0.2596 |
| `lightgbm` | `boosting_ensemble` | `l2` | — | 0.7900 | 0.6317 | 0.5781 | 0.1217 | 0.2561 |
| `xgboost` | `boosting_ensemble` | `l2` | — | 0.7848 | 0.6309 | 0.5779 | 0.1301 | 0.2842 |
| `lightgbm` | `boosting_ensemble` | `raw` | — | 0.7914 | 0.6309 | 0.5767 | 0.1203 | 0.2561 |
| `xgboost` | `boosting_ensemble` | `raw` | — | 0.7850 | 0.6299 | 0.5769 | 0.1217 | 0.2912 |
| `lightgbm` | `boosting_ensemble` | `l2_svd` | 128 | 0.7735 | 0.6161 | 0.5654 | 0.1147 | 0.2526 |
| `lightgbm` | `boosting_ensemble` | `l2_pca` | 128 | 0.7692 | 0.6131 | 0.5620 | 0.1329 | 0.2421 |
| `xgboost` | `boosting_ensemble` | `l2_svd` | 128 | 0.7653 | 0.6076 | 0.5579 | 0.1133 | 0.2421 |
| `xgboost` | `boosting_ensemble` | `l2_pca` | 128 | 0.7627 | 0.6024 | 0.5517 | 0.1077 | 0.2421 |
| `cosine_knn` | `instance_based` | `l2_svd` | 128 | 0.6865 | 0.5472 | 0.5060 | 0.0881 | 0.3404 |
| `cosine_knn` | `instance_based` | `l2` | — | 0.6811 | 0.5462 | 0.5080 | 0.0867 | 0.3684 |
| `cosine_knn` | `instance_based` | `raw` | — | 0.6811 | 0.5462 | 0.5080 | 0.0867 | 0.3684 |
| `cosine_knn` | `instance_based` | `l2_pca` | 128 | 0.6851 | 0.5440 | 0.5039 | 0.0741 | 0.3158 |
| `random_forest` | `bagging_ensemble` | `l2_svd` | 128 | 0.7065 | 0.4953 | 0.4335 | 0.0056 | 0.1088 |
| `random_forest` | `bagging_ensemble` | `raw` | — | 0.7179 | 0.4918 | 0.4255 | 0.0056 | 0.0772 |
| `random_forest` | `bagging_ensemble` | `l2` | — | 0.7156 | 0.4878 | 0.4209 | 0.0070 | 0.0632 |
| `extra_trees` | `bagging_ensemble` | `l2` | — | 0.7066 | 0.4840 | 0.4202 | 0.0056 | 0.0877 |
| `extra_trees` | `bagging_ensemble` | `raw` | — | 0.7072 | 0.4837 | 0.4191 | 0.0056 | 0.0807 |
| `extra_trees` | `bagging_ensemble` | `l2_svd` | 128 | 0.6979 | 0.4811 | 0.4179 | 0.0112 | 0.0877 |
| `random_forest` | `bagging_ensemble` | `l2_pca` | 128 | 0.7012 | 0.4791 | 0.4162 | 0.0070 | 0.0667 |
| `extra_trees` | `bagging_ensemble` | `l2_pca` | 128 | 0.6937 | 0.4773 | 0.4145 | 0.0112 | 0.0947 |


![Preprocessing Mode and Dimensionality Reduction Ablations](figures/ablation_curves.png)

---

## 4. Preprocessing-Mode Ablation (`harmonized`, `raw`, `tightface`, `degraded`)

| Mode | Model | Family | 7-Class Acc | 7-Class Macro-F1 | Excl-Neutral Macro-F1 | Disgust Recall | Fear Recall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `harmonized` | `shrinkage_lda` | `discriminant` | 0.8292 | 0.7211 | 0.6764 | 0.4573 | 0.4842 |
| `harmonized` | `calibrated_linear_svc` | `linear` | 0.8378 | 0.7091 | 0.6624 | 0.2839 | 0.3368 |
| `harmonized` | `logistic_regression` | `linear` | 0.8195 | 0.6748 | 0.6255 | 0.1972 | 0.2877 |
| `harmonized` | `cosine_knn` | `instance_based` | 0.6811 | 0.5462 | 0.5080 | 0.0867 | 0.3684 |
| `raw` | `shrinkage_lda` | `discriminant` | 0.8305 | 0.7239 | 0.6785 | 0.4727 | 0.4947 |
| `raw` | `calibrated_linear_svc` | `linear` | 0.8389 | 0.7085 | 0.6605 | 0.2769 | 0.3298 |
| `raw` | `logistic_regression` | `linear` | 0.8243 | 0.6788 | 0.6269 | 0.2056 | 0.2842 |
| `raw` | `cosine_knn` | `instance_based` | 0.7097 | 0.5678 | 0.5163 | 0.0979 | 0.3684 |
| `tightface` | `shrinkage_lda` | `discriminant` | 0.8253 | 0.7188 | 0.6749 | 0.4685 | 0.4912 |
| `tightface` | `calibrated_linear_svc` | `linear` | 0.8345 | 0.7055 | 0.6595 | 0.2755 | 0.3368 |
| `tightface` | `logistic_regression` | `linear` | 0.8171 | 0.6733 | 0.6247 | 0.1944 | 0.2947 |
| `tightface` | `cosine_knn` | `instance_based` | 0.6819 | 0.5407 | 0.5010 | 0.0629 | 0.3579 |
| `degraded` | `shrinkage_lda` | `discriminant` | 0.8257 | 0.7184 | 0.6753 | 0.4587 | 0.4807 |
| `degraded` | `calibrated_linear_svc` | `linear` | 0.8342 | 0.7071 | 0.6621 | 0.2825 | 0.3404 |
| `degraded` | `logistic_regression` | `linear` | 0.8123 | 0.6709 | 0.6253 | 0.2056 | 0.2842 |
| `degraded` | `cosine_knn` | `instance_based` | 0.6542 | 0.5332 | 0.5122 | 0.0825 | 0.3719 |

---

## 5. Class-Imbalance Mitigation Study (In-Fold Strategies & OOF Post-Processing)

| Category | Best Configuration (`run_id`) | Before Macro-F1 | After Macro-F1 | Excl-Neutral Macro-F1 | Disgust Recall | Fear Recall | Before Log-Loss | After Log-Loss |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Unweighted) | `unweighted__none__none` | 0.6748 | **0.6748** | 0.6255 | 0.1972 | 0.2877 | 0.5581 | 0.5581 |
| Class Weighting | `balanced__none__isotonic` | 0.6802 | **0.7108** | 0.6683 | 0.3958 | 0.4982 | 0.6468 | 0.5458 |
| Oversampling | `unweighted__adasyn__logit_bias` | 0.7005 | **0.7208** | 0.6791 | 0.4448 | 0.4351 | 0.5791 | 0.5257 |
| Undersampling / Hybrid | `unweighted__smote_tomek__isotonic` | 0.7002 | **0.7161** | 0.6738 | 0.4112 | 0.4877 | 0.5756 | 0.5254 |
| OOF Post-Processing | `unweighted__none__prior_adjustment` | 0.6748 | **0.7035** | 0.6590 | 0.3413 | 0.4246 | 0.5581 | 0.5716 |


![Class-Imbalance Strategy Comparison](figures/imbalance_comparison.png)

---

## 6. Ensembles & Split Consistency (5-Fold CV OOF vs `head_val` vs Held-Out `test_clean`)

| Candidate | Split | Stage | 7-Class Acc | 7-Class Macro-F1 | Excl-Neutral Macro-F1 | Disgust Recall | Fear Recall | Log-Loss |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `standalone` | 5-Fold CV OOF | Raw | 0.8303 | 0.7245 | 0.6802 | 0.4615 | 0.4982 | 0.6782 |
| `standalone` | 5-Fold CV OOF | Post (temperature+logit_bias) | 0.8325 | 0.7236 | 0.6788 | 0.4531 | 0.4491 | 0.5078 |
| `soft_voting_ensemble` | 5-Fold CV OOF | Raw | 0.8382 | 0.7325 | 0.6894 | 0.4280 | 0.5053 | 0.5050 |
| `soft_voting_ensemble` | 5-Fold CV OOF | Post (temperature+logit_bias) | 0.8361 | 0.7303 | 0.6874 | 0.4517 | 0.4561 | 0.4874 |
| `oof_stacking_ensemble` | 5-Fold CV OOF | Raw | 0.8421 | 0.7305 | 0.6870 | 0.3818 | 0.4386 | 0.4777 |
| `oof_stacking_ensemble` | 5-Fold CV OOF | Post (temperature+logit_bias) | 0.8377 | 0.7342 | 0.6913 | 0.4713 | 0.5158 | 0.4986 |
| `standalone` | `head_val` (N=2,457) | Raw | 0.8242 | 0.7245 | 0.6802 | 0.4953 | 0.5814 | 0.6723 |
| `standalone` | `head_val` (N=2,457) | Post | 0.8250 | 0.7259 | 0.6819 | 0.4579 | 0.5581 | 0.5033 |
| `soft_voting_ensemble` | `head_val` (N=2,457) | Raw | 0.8335 | 0.7379 | 0.6962 | 0.5327 | 0.6279 | 0.5155 |
| `soft_voting_ensemble` | `head_val` (N=2,457) | Post | 0.8364 | 0.7412 | 0.7000 | 0.5421 | 0.5814 | 0.4972 |
| `oof_stacking_ensemble` | `head_val` (N=2,457) | Raw | 0.8364 | 0.7368 | 0.6941 | 0.4112 | 0.5349 | 0.4852 |
| `oof_stacking_ensemble` | `head_val` (N=2,457) | Post | 0.8388 | 0.7440 | 0.7029 | 0.4579 | 0.5581 | 0.4931 |
| **`standalone`** | **`test_clean` (N=3,625)** | Raw | 0.8204 | **0.7282** | 0.6841 | 0.4194 | 0.6154 | 0.6991 |
| **`standalone`** | **`test_clean` (N=3,625)** | Post-Processed | 0.8259 | **0.7335** | 0.6903 | 0.4000 | 0.5385 | 0.5246 |
| **`oof_stacking_ensemble`** | **`test_clean` (N=3,625)** | Raw | 0.8348 | **0.7401** | 0.6980 | 0.3484 | 0.5538 | 0.5012 |
| **`oof_stacking_ensemble`** | **`test_clean` (N=3,625)** | Post-Processed | 0.8337 | **0.7433** | 0.7018 | 0.4581 | 0.6000 | 0.5144 |


![Standalone Confusion Matrix](figures/confusion_matrix_standalone.png)


![Ensemble Confusion Matrix](figures/confusion_matrix_ensemble.png)

---

## 7. Per-Class Recall Breakdown (Canonical 7-Class Ordering)

| Model / Strategy | Anger | Disgust | Fear | Happiness | Neutral | Sadness | Surprise |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned LogReg (RAF-DB full test (N=4,095)) | 0.8113 | 0.1852 | 0.3857 | 0.9126 | 0.9899 | 0.6762 | 0.6514 |
| Stage-1 PyTorch MLP (RAF-DB test_clean (N=3,625)) | 0.7906 | 0.3935 | 0.5077 | 0.8864 | 0.9921 | 0.6604 | 0.7279 |
| Stage-2 ConvNeXt (RAF-DB) (RAF-DB test_clean (N=3,625)) | 0.8691 | 0.7097 | 0.5846 | 0.9138 | 1.0000 | 0.8438 | 0.8469 |
| shrinkage_lda [discriminant] (CV) | 0.7925 | 0.4615 | 0.4982 | 0.8822 | 0.9937 | 0.6806 | 0.7121 |
| calibrated_linear_svc [linear] (CV) | 0.7885 | 0.2839 | 0.3368 | 0.9262 | 0.9961 | 0.7235 | 0.7175 |
| rbf_svm [kernel] (CV) | 0.7897 | 0.1888 | 0.3088 | 0.8938 | 0.9833 | 0.6822 | 0.6718 |
| lightgbm [boosting_ensemble] (CV) | 0.7784 | 0.1217 | 0.2561 | 0.8925 | 0.9778 | 0.6346 | 0.5604 |
| cosine_knn [instance_based] (CV) | 0.5758 | 0.0881 | 0.3404 | 0.8391 | 0.8729 | 0.5483 | 0.4211 |
| random_forest [bagging_ensemble] (CV) | 0.6591 | 0.0056 | 0.1088 | 0.8862 | 0.9420 | 0.4641 | 0.2926 |
| Imbalance Best: unweighted__adasyn__logit_bias (CV) | 0.7618 | 0.4448 | 0.4351 | 0.8974 | 0.9845 | 0.7116 | 0.7252 |
| shrinkage_lda_raw (Post, test_clean) | 0.7906 | 0.4000 | 0.5385 | 0.8702 | 0.9955 | 0.7229 | 0.7177 |
| oof_stacking_ensemble (Post, test_clean) | 0.7814 | 0.4581 | 0.6000 | 0.8884 | 0.9955 | 0.7312 | 0.7177 |


![Per-Class Recall Heatmap](figures/per_class_recall_heatmap.png)

---

## 8. Probability Calibration & Reliability (test_clean)

| Model / Stage | Bins | ECE | MCE |
| :--- | ---: | ---: | ---: |
| Standalone Raw (test_clean) | 10 | 0.0938 | 0.2332 |
| Standalone Post-Processed (test_clean) | 10 | 0.0237 | 0.1811 |
| Ensemble Raw (test_clean) | 10 | 0.0181 | 0.0749 |
| Ensemble Post-Processed (test_clean) | 10 | 0.0137 | 0.1276 |


![Calibration Reliability Diagram](figures/calibration_reliability.png)
