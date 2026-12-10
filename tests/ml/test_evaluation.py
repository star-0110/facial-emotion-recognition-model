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
    compute_metrics,
    evaluate_head_validation,
    run_stratified_cv,
)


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


if __name__ == "__main__":
    unittest.main()
