import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.postprocess import (
    IsotonicCalibrator,
    LogitBiasOptimizer,
    PlattCalibrator,
    PostprocessConfig,
    PostprocessPipeline,
    PriorLogitAdjuster,
    TemperatureScaler,
    apply_logit_bias,
    evaluate_oof_postprocess,
    parse_postprocess_spec,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _make_imbalanced_biased_oof(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic OOF probabilities where majority classes suppress disgust(1) and fear(2)."""
    rng = np.random.default_rng(seed)
    counts = [60, 18, 15, 140, 120, 45, 35]
    y_parts = []
    logit_parts = []
    # Majority classes (3: happiness, 4: neutral) have strong positive prior bias;
    # minority classes (1: disgust, 2: fear) have strong negative prior bias.
    class_bias = np.array([0.0, -1.3, -1.5, 0.9, 0.8, -0.1, -0.1], dtype=np.float64)
    for cls, n in enumerate(counts):
        base = rng.normal(loc=0.0, scale=0.65, size=(n, 7))
        base[:, cls] += 1.6
        base += class_bias[None, :]
        logit_parts.append(base)
        y_parts.append(np.full(n, cls, dtype=np.int64))
    probs = _softmax(np.vstack(logit_parts))
    y_true = np.concatenate(y_parts)
    return probs, y_true


class TestOOFCalibration(unittest.TestCase):
    def test_temperature_scaling_reduces_nll_on_overconfident_probs_and_preserves_argmax(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        # Draw labels from the true calibrated distribution softmax(true_logits),
        # then supply overconfident softmax(true_logits * 3.0) so T_true ~= 3.0.
        true_logits = rng.normal(loc=0.0, scale=1.2, size=(350, 7))
        true_probs = _softmax(true_logits)
        y_true = np.array(
            [rng.choice(7, p=row) for row in true_probs], dtype=np.int64
        )
        overconfident_probs = _softmax(true_logits * 3.0)

        before_nll = float(log_loss(y_true, overconfident_probs, labels=list(range(7))))
        scaler = TemperatureScaler().fit(overconfident_probs, y_true)
        calibrated = scaler.transform(overconfident_probs)
        after_nll = float(log_loss(y_true, calibrated, labels=list(range(7))))

        self.assertGreater(scaler.temperature_, 2.0)
        self.assertEqual(calibrated.shape, overconfident_probs.shape)
        self.assertTrue(np.all(np.isfinite(calibrated)))
        self.assertTrue(np.all(calibrated >= 0.0))
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)
        self.assertLess(after_nll, before_nll)
        np.testing.assert_array_equal(
            np.argmax(overconfident_probs, axis=1), np.argmax(calibrated, axis=1)
        )

    def test_platt_and_isotonic_calibrators_produce_valid_distributions_and_improve_nll(
        self,
    ) -> None:
        probs, y_true = _make_imbalanced_biased_oof(seed=11)
        # Sharpen probabilities so calibration has clear room to reduce log-loss
        sharp_probs = _softmax(np.log(np.clip(probs, 1e-12, 1.0)) * 2.5)
        before_nll = float(log_loss(y_true, sharp_probs, labels=list(range(7))))

        for cal_cls in (PlattCalibrator, IsotonicCalibrator):
            cal = cal_cls().fit(sharp_probs, y_true)
            calibrated = cal.transform(sharp_probs)
            self.assertEqual(calibrated.shape, sharp_probs.shape)
            self.assertTrue(np.all(np.isfinite(calibrated)))
            self.assertTrue(np.all(calibrated >= 0.0))
            np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)
            after_nll = float(log_loss(y_true, calibrated, labels=list(range(7))))
            self.assertLess(after_nll, before_nll)


class TestPriorAdjustmentAndLogitBias(unittest.TestCase):
    def test_prior_logit_adjustment_matches_exact_formula_and_grid_search_improves_macro_f1(
        self,
    ) -> None:
        # Exact formula check on small deterministic example
        probs = np.array(
            [
                [0.2, 0.1, 0.7],
                [0.5, 0.25, 0.25],
                [0.1, 0.2, 0.7],
                [0.1, 0.1, 0.8],
            ],
            dtype=np.float64,
        )
        y = np.array([0, 1, 2, 2], dtype=np.int64)
        # Priors = [0.25, 0.25, 0.5]
        adjuster = PriorLogitAdjuster(tau=1.0)
        self.assertIsNone(adjuster.effective_bias())
        adjuster.fit(probs, y)
        expected_bias = -1.0 * np.log(np.array([0.25, 0.25, 0.5]))
        eff_bias = adjuster.effective_bias()
        assert eff_bias is not None
        np.testing.assert_allclose(eff_bias, expected_bias, atol=1e-9)
        expected_logits = np.log(probs) - 1.0 * np.log(np.array([0.25, 0.25, 0.5])[None, :])
        np.testing.assert_allclose(adjuster.transform_logits(probs), expected_logits, atol=1e-9)

        # Grid-searched tau on imbalanced synthetic OOF data improves Macro-F1 & minority recall
        oof_probs, oof_y = _make_imbalanced_biased_oof(seed=19)
        res = evaluate_oof_postprocess(oof_probs, oof_y, method="prior_adjustment")
        self.assertGreaterEqual(res["after"]["macro_f1"], res["before"]["macro_f1"])
        self.assertGreater(res["after"]["macro_f1"], res["before"]["macro_f1"])
        self.assertGreater(
            res["after"]["disgust_recall"] + res["after"]["fear_recall"],
            res["before"]["disgust_recall"] + res["before"]["fear_recall"],
        )

    def test_logit_bias_optimizer_monotonically_improves_imbalanced_oof_macro_f1_and_recall(
        self,
    ) -> None:
        oof_probs, oof_y = _make_imbalanced_biased_oof(seed=42)
        opt_1 = LogitBiasOptimizer().fit(oof_probs, oof_y)
        opt_2 = LogitBiasOptimizer().fit(oof_probs, oof_y)

        # Deterministic and median-centered
        np.testing.assert_allclose(opt_1.bias_, opt_2.bias_)
        self.assertAlmostEqual(float(np.median(opt_1.bias_)), 0.0, places=10)

        res = evaluate_oof_postprocess(oof_probs, oof_y, method="logit_bias")
        self.assertGreater(res["after"]["macro_f1"], res["before"]["macro_f1"])
        self.assertGreater(res["after"]["excl_neutral_macro_f1"], res["before"]["excl_neutral_macro_f1"])
        self.assertGreater(res["after"]["disgust_recall"], res["before"]["disgust_recall"])
        self.assertGreater(res["after"]["fear_recall"], res["before"]["fear_recall"])

        # Output probabilities remain valid normalized distributions
        np.testing.assert_allclose(res["probabilities"].sum(axis=1), 1.0, atol=1e-6)

        # Already-perfect predictions never degrade
        perfect_probs = np.eye(7, dtype=np.float64)[oof_y] * 0.94 + 0.06 / 7.0
        perfect_res = evaluate_oof_postprocess(perfect_probs, oof_y, method="logit_bias")
        self.assertGreaterEqual(perfect_res["after"]["macro_f1"], perfect_res["before"]["macro_f1"])
        self.assertAlmostEqual(perfect_res["after"]["macro_f1"], 1.0, places=12)

    def test_composed_postprocess_pipeline_and_spec_validation(self) -> None:
        self.assertEqual(parse_postprocess_spec("none"), ("none", "none"))
        self.assertEqual(parse_postprocess_spec("temperature"), ("temperature", "none"))
        self.assertEqual(parse_postprocess_spec("logit_bias"), ("none", "logit_bias"))
        self.assertEqual(
            parse_postprocess_spec("temperature+logit_bias"), ("temperature", "logit_bias")
        )
        with self.assertRaisesRegex(ValueError, "Unknown postprocess"):
            parse_postprocess_spec("magic_scaler")
        with self.assertRaisesRegex(ValueError, "Multiple calibrators"):
            parse_postprocess_spec("temperature+platt")

        oof_probs, oof_y = _make_imbalanced_biased_oof(seed=99)
        res = evaluate_oof_postprocess(oof_probs, oof_y, method="temperature+logit_bias")
        self.assertEqual(res["calibrator"], "temperature")
        self.assertEqual(res["adjustment"], "logit_bias")
        for section in ("before", "after"):
            for key in (
                "macro_f1",
                "excl_neutral_macro_f1",
                "disgust_recall",
                "fear_recall",
                "per_class_recall",
                "accuracy",
                "confusion_matrix",
            ):
                self.assertIn(key, res[section])
        self.assertGreaterEqual(res["after"]["macro_f1"], res["before"]["macro_f1"])

        # Reusable PostprocessPipeline applies cleanly to new probabilities
        pipe = PostprocessPipeline("temperature+logit_bias").fit(oof_probs, oof_y)
        preds = pipe.predict(oof_probs)
        np.testing.assert_array_equal(preds, res["predictions"])
        self.assertEqual(res["evaluation_mode"], "in_sample")

    def test_logit_bias_shifts_monotonically_move_target_class_probabilities(self) -> None:
        oof_probs, _ = _make_imbalanced_biased_oof(seed=51)
        deltas = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]

        for target_cls in (1, 2, 4):
            shifted_series = []
            for delta in deltas:
                bias = np.zeros(oof_probs.shape[1], dtype=np.float64)
                bias[target_cls] = delta
                shifted = apply_logit_bias(oof_probs, bias)
                self.assertEqual(shifted.shape, oof_probs.shape)
                self.assertTrue(np.all(np.isfinite(shifted)))
                self.assertTrue(np.all(shifted >= 0.0))
                np.testing.assert_allclose(shifted.sum(axis=1), 1.0, atol=1e-12)

                opt = LogitBiasOptimizer()
                opt.bias_ = bias
                np.testing.assert_allclose(opt.transform_proba(oof_probs), shifted, atol=1e-12)
                shifted_series.append(shifted[:, target_cls])

            # Increasing target class bias strictly increases P(y=c) for every sample
            for low, high in zip(shifted_series[:-1], shifted_series[1:]):
                self.assertTrue(np.all(high > low))
            # Decreasing target class bias strictly decreases P(y=c) for every sample
            for high, low in zip(reversed(shifted_series[1:]), reversed(shifted_series[:-1])):
                self.assertTrue(np.all(low < high))

    def test_cross_fitted_oof_postprocess_prevents_target_fold_leakage(self) -> None:
        oof_probs, oof_y = _make_imbalanced_biased_oof(seed=63)
        # Build 3 stratified folds partitioning 0..N-1 cleanly
        fold_lists: list[list[int]] = [[], [], []]
        for cls in range(7):
            cls_idx = np.flatnonzero(oof_y == cls)
            for pos, sample_idx in enumerate(cls_idx):
                fold_lists[pos % 3].append(int(sample_idx))

        cfg = PostprocessConfig(bias_bounds=(-1.5, 1.5), bias_grid_size=13, bias_rounds=2)
        res = evaluate_oof_postprocess(
            oof_probs,
            oof_y,
            method="temperature+logit_bias",
            config=cfg,
            fold_indices=fold_lists,
        )
        self.assertEqual(res["evaluation_mode"], "cross_fitted_oof")
        self.assertEqual(res["probabilities"].shape, oof_probs.shape)
        self.assertTrue(np.all(np.isfinite(res["probabilities"])))
        self.assertTrue(np.all(res["probabilities"] >= 0.0))
        np.testing.assert_allclose(res["probabilities"].sum(axis=1), 1.0, atol=1e-6)
        self.assertIn("fitted_params", res)
        self.assertEqual(res["params"], res["fitted_params"])

        # Zero target-fold leakage proof: corrupting labels strictly inside fold 0 must NOT
        # affect fold 0's cross-fitted predictions (its post-processor is fit only on folds 1 & 2)
        fold0 = np.asarray(fold_lists[0], dtype=np.int64)
        perturbed_y = oof_y.copy()
        perturbed_y[fold0] = (perturbed_y[fold0] + 1) % 7
        res_perturbed = evaluate_oof_postprocess(
            oof_probs,
            perturbed_y,
            method="temperature+logit_bias",
            config=cfg,
            fold_indices=fold_lists,
        )
        np.testing.assert_allclose(
            res["probabilities"][fold0],
            res_perturbed["probabilities"][fold0],
            atol=1e-12,
            rtol=1e-12,
        )

        # Invalid fold partitions are rejected cleanly
        with self.assertRaisesRegex(ValueError, "at least 2 folds"):
            evaluate_oof_postprocess(oof_probs, oof_y, method="temperature", fold_indices=[list(range(len(oof_y)))])
        with self.assertRaisesRegex(ValueError, "partition"):
            evaluate_oof_postprocess(oof_probs, oof_y, method="temperature", fold_indices=[fold_lists[0], fold_lists[1]])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            evaluate_oof_postprocess(
                oof_probs,
                oof_y,
                method="temperature",
                fold_indices=[fold_lists[0], fold_lists[1], fold_lists[2] + [fold_lists[0][0]]],
            )


if __name__ == "__main__":
    unittest.main()
