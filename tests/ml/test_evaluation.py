import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import BaseEstimator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.evaluation import (
    EvalConfig,
    compute_calibration_reliability,
    compute_metrics,
    evaluate_head_validation,
    run_stratified_cv,
)
from src.ml.models import list_models


class TestEvaluation(unittest.TestCase):
    def test_metrics_include_required_sections_and_exact_values(self) -> None:
        # 0:anger, 1:disgust, 2:fear, 3:happiness, 4:neutral, 5:sadness, 6:surprise
        y_true = np.array([0, 0, 1, 2, 3, 4, 4, 5, 6])
        y_pred = np.array([0, 1, 1, 2, 3, 4, 5, 5, 6])

        metrics = compute_metrics(y_true, y_pred)

        self.assertEqual(
            set(metrics["per_class_recall"]),
            {"anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"},
        )
        self.assertAlmostEqual(metrics["accuracy"], 7 / 9)
        self.assertAlmostEqual(metrics["excl_neutral_accuracy"], 6 / 7)
        self.assertAlmostEqual(metrics["per_class_recall"]["anger"], 0.5)
        self.assertAlmostEqual(metrics["disgust_recall"], 1.0)
        self.assertAlmostEqual(metrics["fear_recall"], 1.0)
        self.assertAlmostEqual(metrics["per_class_recall"]["neutral"], 0.5)
        self.assertGreater(metrics["macro_f1"], 0.0)
        self.assertGreater(metrics["excl_neutral_macro_f1"], 0.0)
        self.assertEqual(len(metrics["confusion_matrix"]), 7)
        self.assertTrue(all(len(row) == 7 for row in metrics["confusion_matrix"]))

    def test_synthetic_oof_probabilities_are_normalized_and_deterministic(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(35, 8)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)

        for model_name in ("logistic_regression", "shrinkage_lda"):
            config = EvalConfig(model_name=model_name, preprocess="l2_pca", seed=42, pca_components=4)
            first = run_stratified_cv(x, y, config=config)
            second = run_stratified_cv(x, y, config=config)

            probabilities = first["probabilities"]
            self.assertEqual(probabilities.shape, (35, 7))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
            np.testing.assert_array_equal(probabilities, second["probabilities"])
            self.assertEqual(len(first["fold_indices"]), 5)
            all_oof = sorted(idx for fold in first["fold_indices"] for idx in fold)
            self.assertEqual(all_oof, list(range(35)))

    def test_auxiliary_data_only_augments_training_folds_and_validates_shapes(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(size=(35, 8)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)
        aux_x = rng.normal(size=(14, 8)).astype(np.float32)
        aux_y = np.repeat(np.arange(7), 2)

        config = EvalConfig(model_name="logistic_regression", preprocess="l2", seed=42)
        result = run_stratified_cv(x, y, config=config, auxiliary_datasets=[(aux_x, aux_y)])
        # OOF output shape strictly matches primary RAF-DB rows, never auxiliary rows
        self.assertEqual(result["probabilities"].shape, (35, 7))

        bad_aux_x = rng.normal(size=(14, 5)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "feature dimension"):
            run_stratified_cv(x, y, config=config, auxiliary_datasets=[(bad_aux_x, aux_y)])

    def test_evaluate_head_validation_produces_normalized_probs_and_rejects_overlap(self) -> None:
        rng = np.random.default_rng(19)
        x_full = rng.normal(size=(28, 6)).astype(np.float32)
        y_full = np.repeat(np.arange(7), 4)
        train_idx = [i for i in range(28) if i % 4 != 0]
        val_idx = [i for i in range(28) if i % 4 == 0]

        config = EvalConfig(model_name="shrinkage_lda", preprocess="l2_std", seed=42)
        res = evaluate_head_validation(x_full, y_full, train_idx, val_idx, config=config)

        self.assertEqual(res["probabilities"].shape, (len(val_idx), 7))
        np.testing.assert_allclose(res["probabilities"].sum(axis=1), 1.0)
        self.assertIn("disgust_recall", res["metrics"])
        self.assertIn("fear_recall", res["metrics"])

        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_head_validation(
                x_full,
                y_full,
                train_idx + [val_idx[0]],
                val_idx,
                config=config,
            )

    def test_non_finite_probabilities_raise_runtime_error(self) -> None:
        class _NaNClassifier(BaseEstimator):
            def fit(self, x, y):
                self.classes_ = np.arange(7)
                return self

            def predict_proba(self, x):
                return np.full((x.shape[0], 7), np.nan, dtype=np.float64)

        rng = np.random.default_rng(3)
        x = rng.normal(size=(35, 4)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)
        config = EvalConfig(model_name="logistic_regression", preprocess="l2", seed=42)
        with patch("src.ml.evaluation.build_baseline_model", return_value=_NaNClassifier()):
            with self.assertRaisesRegex(RuntimeError, "invalid probability"):
                run_stratified_cv(x, y, config=config)

    def test_all_registered_model_families_run_through_stratified_cv_deterministically(self) -> None:
        rng = np.random.default_rng(29)
        x = rng.normal(size=(35, 8)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)

        fast_overrides = {
            "extra_trees": {"n_estimators": 15},
            "random_forest": {"n_estimators": 15},
            "lightgbm": {"n_estimators": 15},
            "xgboost": {"n_estimators": 15},
            "cosine_knn": {"n_neighbors": 5},
        }
        for model_name in list_models():
            config = EvalConfig(
                model_name=model_name,
                preprocess="l2",
                seed=42,
                model_params=fast_overrides.get(model_name),
            )
            first = run_stratified_cv(x, y, config=config, n_splits=5)
            second = run_stratified_cv(x, y, config=config, n_splits=5)

            probs = first["probabilities"]
            self.assertEqual(probs.shape, (35, 7), msg=model_name)
            self.assertTrue(np.all(np.isfinite(probs)), msg=model_name)
            self.assertTrue(np.all(probs >= 0.0), msg=model_name)
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5, err_msg=model_name)
            np.testing.assert_allclose(probs, second["probabilities"], atol=1e-6, err_msg=model_name)
            self.assertIn("macro_f1", first["metrics"])
            self.assertIn("excl_neutral_macro_f1", first["metrics"])

    def test_eval_config_model_params_are_applied_and_defensively_copied(self) -> None:
        rng = np.random.default_rng(31)
        x = rng.normal(size=(35, 8)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)

        params = {"C": 100.0}
        config_weak = EvalConfig(
            model_name="logistic_regression",
            preprocess="l2",
            seed=42,
            model_params=params,
        )
        # Mutating caller dict must not mutate config
        params["C"] = 0.01
        self.assertEqual(config_weak.model_params["C"], 100.0)

        config_strong = EvalConfig(
            model_name="logistic_regression",
            preprocess="l2",
            seed=42,
            model_params={"C": 0.01},
        )
        res_weak = run_stratified_cv(x, y, config=config_weak)
        res_strong = run_stratified_cv(x, y, config=config_strong)
        self.assertFalse(
            np.allclose(res_weak["probabilities"], res_strong["probabilities"], atol=1e-3)
        )

    def test_cv_and_head_validation_support_raw_pca_and_svd_feature_modes(self) -> None:
        rng = np.random.default_rng(37)
        x = rng.normal(size=(35, 8)).astype(np.float32)
        y = np.repeat(np.arange(7), 5)
        train_idx = [i for i in range(35) if i % 5 != 0]
        val_idx = [i for i in range(35) if i % 5 == 0]

        for preprocess, comps in (("raw", None), ("pca", 4), ("svd", 4), ("l2_svd", 4)):
            config = EvalConfig(
                model_name="rbf_svm",
                preprocess=preprocess,
                seed=42,
                pca_components=comps,
                model_params={"C": 1.0},
            )
            cv_first = run_stratified_cv(x, y, config=config, n_splits=5)
            cv_second = run_stratified_cv(x, y, config=config, n_splits=5)
            np.testing.assert_allclose(
                cv_first["probabilities"], cv_second["probabilities"], atol=1e-6, err_msg=preprocess
            )
            head = evaluate_head_validation(x, y, train_idx, val_idx, config=config)
            self.assertEqual(head["probabilities"].shape, (len(val_idx), 7))
            np.testing.assert_allclose(head["probabilities"].sum(axis=1), 1.0, atol=1e-5)

    def test_compute_calibration_reliability_matches_worked_ece_and_mce(self) -> None:
        y_true = np.array([0, 1, 2, 3], dtype=np.int64)
        probs = np.array(
            [
                [0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.2, 0.2, 0.4, 0.2, 0.0, 0.0, 0.0],
                [0.2, 0.2, 0.2, 0.4, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        rel = compute_calibration_reliability(y_true, probs, n_bins=2)
        self.assertEqual(rel["n_bins"], 2)
        self.assertEqual(rel["bin_edges"], [0.0, 0.5, 1.0])
        self.assertEqual(rel["bin_counts"], [2, 2])
        self.assertAlmostEqual(rel["ece"], 0.475, places=12)
        self.assertAlmostEqual(rel["mce"], 0.6, places=12)
        self.assertAlmostEqual(rel["bin_confidences"][0], 0.4, places=12)
        self.assertAlmostEqual(rel["bin_accuracies"][0], 1.0, places=12)
        self.assertAlmostEqual(rel["bin_confidences"][1], 0.85, places=12)
        self.assertAlmostEqual(rel["bin_accuracies"][1], 0.5, places=12)

    def test_compute_calibration_reliability_rejects_out_of_range_labels(self) -> None:
        probs = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
            ],
            dtype=np.float64,
        )
        with self.assertRaisesRegex(ValueError, "y_true"):
            compute_calibration_reliability(np.array([-1, 0], dtype=np.int64), probs, n_bins=2)
        with self.assertRaisesRegex(ValueError, "y_true"):
            compute_calibration_reliability(np.array([0, 3], dtype=np.int64), probs, n_bins=2)


if __name__ == "__main__":
    unittest.main()
