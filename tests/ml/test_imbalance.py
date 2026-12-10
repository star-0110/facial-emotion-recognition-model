import sys
import unittest
from pathlib import Path

import numpy as np
from imblearn.base import BaseSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.imbalance import (
    EmbeddingJitterSampler,
    EmbeddingMixupSampler,
    ImbalanceConfig,
    VALID_OVERSAMPLERS,
    VALID_UNDERSAMPLERS,
    VALID_WEIGHTING_STRATEGIES,
    build_imbalance_pipeline,
    build_sampler,
    compute_class_weights,
    compute_sample_weights,
    get_available_models,
    run_imbalance_cv,
)


class TestCostSensitiveWeighting(unittest.TestCase):
    def test_unweighted_returns_unit_weights_for_all_present_classes(self) -> None:
        y = np.array([0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
        weights = compute_class_weights(y, strategy="unweighted")
        self.assertEqual(weights, {0: 1.0, 1: 1.0, 2: 1.0})

        sample_weights = compute_sample_weights(y, strategy="unweighted")
        np.testing.assert_allclose(sample_weights, np.ones_like(y, dtype=np.float64))

    def test_balanced_weights_match_exact_hand_computed_values(self) -> None:
        # Counts: {0: 1, 1: 4, 2: 16}, N=21, K=3 -> N / (K * n_c)
        y = np.array([0] * 1 + [1] * 4 + [2] * 16, dtype=np.int64)
        weights = compute_class_weights(y, strategy="balanced")
        self.assertAlmostEqual(weights[0], 7.0, places=12)
        self.assertAlmostEqual(weights[1], 1.75, places=12)
        self.assertAlmostEqual(weights[2], 7.0 / 16.0, places=12)

        sample_weights = compute_sample_weights(y, strategy="balanced")
        self.assertEqual(sample_weights.shape, y.shape)
        self.assertAlmostEqual(float(sample_weights.sum()), float(len(y)), places=10)

    def test_inverse_sqrt_weights_match_exact_hand_computed_values(self) -> None:
        # Counts: {0: 1, 1: 4, 2: 16} -> raw [1, 1/2, 1/4], mean=7/12 -> [12/7, 6/7, 3/7]
        y = np.array([0] * 1 + [1] * 4 + [2] * 16, dtype=np.int64)
        weights = compute_class_weights(y, strategy="inverse_sqrt")
        self.assertAlmostEqual(weights[0], 12.0 / 7.0, places=12)
        self.assertAlmostEqual(weights[1], 6.0 / 7.0, places=12)
        self.assertAlmostEqual(weights[2], 3.0 / 7.0, places=12)
        self.assertAlmostEqual(float(np.mean(list(weights.values()))), 1.0, places=12)

    def test_effective_number_weights_match_cui_2019_hand_computed_values(self) -> None:
        # Counts: {0: 1, 1: 2, 2: 4}, beta=0.5 -> normalized weights [15/11, 10/11, 8/11]
        y = np.array([0] * 1 + [1] * 2 + [2] * 4, dtype=np.int64)
        weights = compute_class_weights(y, strategy="effective_number", beta=0.5)
        self.assertAlmostEqual(weights[0], 15.0 / 11.0, places=12)
        self.assertAlmostEqual(weights[1], 10.0 / 11.0, places=12)
        self.assertAlmostEqual(weights[2], 8.0 / 11.0, places=12)
        self.assertAlmostEqual(float(np.mean(list(weights.values()))), 1.0, places=12)

        sample_weights = compute_sample_weights(y, strategy="effective_number", beta=0.5)
        expected = np.array(
            [15.0 / 11.0] * 1 + [10.0 / 11.0] * 2 + [8.0 / 11.0] * 4,
            dtype=np.float64,
        )
        np.testing.assert_allclose(sample_weights, expected, rtol=1e-12, atol=1e-12)

    def test_effective_number_approaches_uniform_as_beta_nears_zero_and_balanced_as_beta_nears_one(
        self,
    ) -> None:
        y = np.array([0] * 5 + [1] * 50 + [2] * 500, dtype=np.int64)
        near_uniform = compute_class_weights(y, strategy="effective_number", beta=1e-9)
        self.assertAlmostEqual(near_uniform[0], 1.0, places=6)
        self.assertAlmostEqual(near_uniform[2], 1.0, places=6)

        near_inverse = compute_class_weights(y, strategy="effective_number", beta=0.999999)
        # Ratio w_0 / w_2 should approach n_2 / n_0 = 100
        self.assertAlmostEqual(near_inverse[0] / near_inverse[2], 100.0, delta=0.1)

    def test_invalid_weighting_inputs_raise_value_error(self) -> None:
        self.assertEqual(
            VALID_WEIGHTING_STRATEGIES,
            ("unweighted", "balanced", "inverse_sqrt", "effective_number"),
        )
        y = np.array([0, 1, 1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "Unknown weighting"):
            compute_class_weights(y, strategy="bogus")
        with self.assertRaisesRegex(ValueError, "beta"):
            compute_class_weights(y, strategy="effective_number", beta=1.0)
        with self.assertRaisesRegex(ValueError, "beta"):
            compute_class_weights(y, strategy="effective_number", beta=0.0)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            compute_class_weights(np.array([], dtype=np.int64), strategy="balanced")


class TestOversamplersAndEmbeddingSamplers(unittest.TestCase):
    def _make_imbalanced_unit_embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(123)
        counts = [16, 4, 3, 30, 16, 12, 10]
        centers = rng.normal(size=(7, 8))
        xs, ys = [], []
        for cls, n in enumerate(counts):
            pts = centers[cls] + 0.9 * rng.normal(size=(n, 8))
            pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
            xs.append(pts.astype(np.float32))
            ys.append(np.full(n, cls, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    def test_embedding_mixup_balances_classes_preserves_unit_norm_and_is_deterministic(
        self,
    ) -> None:
        x, y = self._make_imbalanced_unit_embeddings()
        n_orig = x.shape[0]
        sampler = EmbeddingMixupSampler(alpha=0.4, l2_normalize=True, random_state=42)
        self.assertIsInstance(sampler, BaseSampler)

        x_res_1, y_res_1 = sampler.fit_resample(x, y)
        x_res_2, y_res_2 = EmbeddingMixupSampler(
            alpha=0.4, l2_normalize=True, random_state=42
        ).fit_resample(x, y)

        # Every class balanced to majority count (30) -> 7 * 30 = 210
        self.assertEqual(x_res_1.shape, (210, 8))
        self.assertEqual(y_res_1.shape, (210,))
        _, counts = np.unique(y_res_1, return_counts=True)
        np.testing.assert_array_equal(counts, np.full(7, 30))
        np.testing.assert_allclose(x_res_1, x_res_2)
        np.testing.assert_array_equal(y_res_1, y_res_2)

        # Synthetic rows have unit L2 norm
        synth_norms = np.linalg.norm(x_res_1[n_orig:], axis=1)
        np.testing.assert_allclose(synth_norms, 1.0, atol=1e-5)

    def test_embedding_mixup_without_l2_normalization_stays_in_intra_class_convex_hull(
        self,
    ) -> None:
        # Class 0 has 6 rows near +1, class 1 has 2 rows in [10, 12]
        x = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.1, 0.1, 0.0],
                [0.9, -0.1, 0.0],
                [1.2, 0.0, 0.1],
                [0.8, 0.0, -0.1],
                [1.0, 0.2, 0.0],
                [10.0, 10.0, 10.0],
                [12.0, 12.0, 12.0],
            ],
            dtype=np.float32,
        )
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
        sampler = EmbeddingMixupSampler(alpha=0.5, l2_normalize=False, random_state=7)
        x_res, y_res = sampler.fit_resample(x, y)

        self.assertEqual(x_res.shape, (12, 3))
        synth_c1 = x_res[8:]
        self.assertTrue(np.all(y_res[8:] == 1))
        self.assertTrue(np.all(synth_c1 >= 10.0 - 1e-6))
        self.assertTrue(np.all(synth_c1 <= 12.0 + 1e-6))

    def test_embedding_jitter_balances_classes_preserves_unit_norm_and_is_deterministic(
        self,
    ) -> None:
        x, y = self._make_imbalanced_unit_embeddings()
        n_orig = x.shape[0]
        sampler = EmbeddingJitterSampler(noise_std=0.05, l2_normalize=True, random_state=17)
        self.assertIsInstance(sampler, BaseSampler)

        x_res_1, y_res_1 = sampler.fit_resample(x, y)
        x_res_2, y_res_2 = EmbeddingJitterSampler(
            noise_std=0.05, l2_normalize=True, random_state=17
        ).fit_resample(x, y)

        self.assertEqual(x_res_1.shape, (210, 8))
        _, counts = np.unique(y_res_1, return_counts=True)
        np.testing.assert_array_equal(counts, np.full(7, 30))
        np.testing.assert_allclose(x_res_1, x_res_2)
        np.testing.assert_array_equal(y_res_1, y_res_2)

        synth_norms = np.linalg.norm(x_res_1[n_orig:], axis=1)
        np.testing.assert_allclose(synth_norms, 1.0, atol=1e-5)

        # Jitter with positive noise_std perturbs synthetic vectors away from exact originals
        orig_c2 = x[y == 2]
        synth_c2 = x_res_1[n_orig:][y_res_1[n_orig:] == 2]
        min_dists = np.min(
            np.linalg.norm(synth_c2[:, None, :] - orig_c2[None, :, :], axis=2), axis=1
        )
        self.assertTrue(np.all(min_dists > 1e-5))

    def test_all_oversamplers_build_and_oversample_small_imbalanced_folds(self) -> None:
        self.assertEqual(
            VALID_OVERSAMPLERS,
            (
                "random_oversampler",
                "smote",
                "borderline_smote",
                "adasyn",
                "embedding_mixup",
                "embedding_jitter",
            ),
        )
        x, y = self._make_imbalanced_unit_embeddings()
        for name in VALID_OVERSAMPLERS:
            sampler = build_sampler(name, seed=42, y_train=y)
            self.assertIsInstance(sampler, BaseSampler)
            x_res, y_res = sampler.fit_resample(x, y)
            self.assertEqual(x_res.shape[1], x.shape[1])
            self.assertGreater(x_res.shape[0], x.shape[0])
            # Minority class 2 (started with 3) gained samples
            self.assertGreater(int(np.sum(y_res == 2)), 3)


class TestUndersamplersAndZeroLeakageCV(unittest.TestCase):
    def _make_imbalanced_cv_dataset(self, seed: int = 21) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        # At least 6 samples per class so 3-fold CV has >= 4 per class in every training fold
        counts = [18, 6, 6, 36, 24, 15, 12]
        centers = rng.normal(size=(7, 8))
        xs, ys = [], []
        for cls, n in enumerate(counts):
            pts = centers[cls] + 0.85 * rng.normal(size=(n, 8))
            pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
            xs.append(pts.astype(np.float32))
            ys.append(np.full(n, cls, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    def test_all_undersamplers_and_hybrids_build_and_resample(self) -> None:
        self.assertEqual(
            VALID_UNDERSAMPLERS,
            ("random_undersampler", "tomek_links", "enn", "smote_tomek", "smote_enn"),
        )
        x, y = self._make_imbalanced_cv_dataset()
        for name in VALID_UNDERSAMPLERS:
            sampler = build_sampler(name, seed=42, y_train=y)
            self.assertIsInstance(sampler, BaseSampler)
            x_res, y_res = sampler.fit_resample(x, y)
            self.assertEqual(x_res.shape[1], x.shape[1])
            self.assertEqual(x_res.shape[0], y_res.shape[0])
            if name == "random_undersampler":
                _, counts = np.unique(y_res, return_counts=True)
                np.testing.assert_array_equal(counts, np.full(7, 6))
            elif name in ("tomek_links", "enn"):
                self.assertLessEqual(x_res.shape[0], x.shape[0])

    def test_zero_validation_fold_contamination_during_in_fold_resampling(self) -> None:
        x, y = self._make_imbalanced_cv_dataset(seed=77)
        for sampler_name in ("smote", "embedding_mixup", "random_undersampler"):
            config = ImbalanceConfig(
                model_name="logistic_regression",
                preprocess="l2_std",
                sampler=sampler_name,
                seed=42,
            )
            base_res = run_imbalance_cv(x, y, config=config, n_splits=3)
            self.assertEqual(base_res["probabilities"].shape, (len(y), 7))
            np.testing.assert_allclose(base_res["probabilities"].sum(axis=1), 1.0, atol=1e-6)

            # Verify fold summaries: training fold was resampled, validation fold untouched
            self.assertEqual(len(base_res["fold_summaries"]), 3)
            for fold_idx, summary in enumerate(base_res["fold_summaries"]):
                val_indices = np.asarray(base_res["fold_indices"][fold_idx], dtype=np.int64)
                expected_val_counts = {
                    int(c): int(cnt)
                    for c, cnt in zip(*np.unique(y[val_indices], return_counts=True))
                }
                self.assertEqual(summary["val_size"], len(val_indices))
                self.assertEqual(summary["val_class_counts"], expected_val_counts)
                if sampler_name in ("smote", "embedding_mixup"):
                    self.assertGreater(summary["train_size_after"], summary["train_size_before"])
                elif sampler_name == "random_undersampler":
                    self.assertLess(summary["train_size_after"], summary["train_size_before"])

            # Behavioral zero-leakage proof: perturbing one validation sample in fold 0
            # must NOT affect any other validation sample's predictions in fold 0.
            fold0_val = base_res["fold_indices"][0]
            x_perturbed = x.copy()
            x_perturbed[fold0_val[0]] = x_perturbed[fold0_val[0]] * 100.0 + 50.0
            pert_res = run_imbalance_cv(x_perturbed, y, config=config, n_splits=3)
            other_val = np.asarray(fold0_val[1:], dtype=np.int64)
            np.testing.assert_allclose(
                base_res["probabilities"][other_val],
                pert_res["probabilities"][other_val],
                atol=1e-12,
                rtol=1e-12,
            )

    def test_in_fold_weighting_applies_cleanly_with_and_without_sampler(self) -> None:
        x, y = self._make_imbalanced_cv_dataset(seed=31)
        unweighted = run_imbalance_cv(
            x,
            y,
            config=ImbalanceConfig(
                model_name="logistic_regression",
                weighting="unweighted",
                sampler="none",
                seed=42,
            ),
            n_splits=3,
        )
        weighted = run_imbalance_cv(
            x,
            y,
            config=ImbalanceConfig(
                model_name="logistic_regression",
                weighting="effective_number",
                effective_beta=0.99,
                sampler="none",
                seed=42,
            ),
            n_splits=3,
        )
        # Cost-sensitive weighting materially changes OOF probabilities on imbalanced data
        self.assertFalse(
            np.allclose(unweighted["probabilities"], weighted["probabilities"], atol=1e-4)
        )

        # Combining undersampling/cleaning + cost-sensitive weighting works without shape mismatch
        combined = run_imbalance_cv(
            x,
            y,
            config=ImbalanceConfig(
                model_name="logistic_regression",
                weighting="effective_number",
                sampler="tomek_links",
                seed=42,
            ),
            n_splits=3,
        )
        self.assertEqual(combined["probabilities"].shape, (len(y), 7))
        np.testing.assert_allclose(combined["probabilities"].sum(axis=1), 1.0, atol=1e-6)

        # Models without sample_weight/class_weight support fail fast with clear ValueError
        with self.assertRaisesRegex(ValueError, "cost-sensitive weighting"):
            run_imbalance_cv(
                x,
                y,
                config=ImbalanceConfig(
                    model_name="shrinkage_lda",
                    weighting="balanced",
                    sampler="none",
                    seed=42,
                ),
                n_splits=3,
            )

        # Shrinkage LDA with unweighted + in-fold oversampling works cleanly
        lda_res = run_imbalance_cv(
            x,
            y,
            config=ImbalanceConfig(
                model_name="shrinkage_lda",
                weighting="unweighted",
                sampler="embedding_mixup",
                seed=42,
            ),
            n_splits=3,
        )
        self.assertEqual(lda_res["probabilities"].shape, (len(y), 7))
        np.testing.assert_allclose(lda_res["probabilities"].sum(axis=1), 1.0, atol=1e-6)

    def test_auxiliary_data_only_augments_training_folds(self) -> None:
        x, y = self._make_imbalanced_cv_dataset(seed=55)
        rng = np.random.default_rng(56)
        aux_x = rng.normal(size=(14, x.shape[1])).astype(np.float32)
        aux_y = np.repeat(np.arange(7, dtype=np.int64), 2)

        config = ImbalanceConfig(
            model_name="logistic_regression",
            weighting="inverse_sqrt",
            sampler="embedding_jitter",
            seed=42,
        )
        res = run_imbalance_cv(x, y, config=config, auxiliary_datasets=[(aux_x, aux_y)], n_splits=3)
        self.assertEqual(res["probabilities"].shape, (len(y), 7))
        # Each training fold saw primary train rows + 14 auxiliary rows before resampling
        for fold_idx, summary in enumerate(res["fold_summaries"]):
            expected_train_before = len(y) - len(res["fold_indices"][fold_idx]) + len(aux_y)
            self.assertEqual(summary["train_size_before"], expected_train_before)

        # Pipeline builder exposes imblearn pipeline cleanly
        pipe = build_imbalance_pipeline(config, y_train=y)
        self.assertIn("l2", pipe.named_steps)
        self.assertIn("sampler", pipe.named_steps)
        self.assertIn("classifier", pipe.named_steps)

    def test_embedding_sampler_l2_normalization_matches_preprocess_geometry(self) -> None:
        x, y = self._make_imbalanced_cv_dataset(seed=71)

        # Standalone samplers keep l2_normalize=True default for direct L2 callers
        self.assertTrue(EmbeddingMixupSampler().l2_normalize)
        self.assertTrue(EmbeddingJitterSampler().l2_normalize)

        # Under l2_std, transformed rows are NOT unit-norm; synthetic rows must NOT be forced to 1.0
        cfg_l2_std = ImbalanceConfig(
            model_name="logistic_regression",
            preprocess="l2_std",
            sampler="embedding_jitter",
            seed=42,
        )
        pipe_l2_std = build_imbalance_pipeline(cfg_l2_std, y_train=y)
        sampler_l2_std = pipe_l2_std.named_steps["sampler"]
        self.assertFalse(sampler_l2_std.l2_normalize)

        x_feat_std = pipe_l2_std[:-2].fit_transform(x, y)
        real_norms_std = np.linalg.norm(x_feat_std, axis=1)
        self.assertFalse(np.allclose(real_norms_std, 1.0, atol=1e-2))
        x_res_std, _ = sampler_l2_std.fit_resample(x_feat_std, y)
        synth_norms_std = np.linalg.norm(x_res_std[len(x) :], axis=1)
        self.assertFalse(np.allclose(synth_norms_std, 1.0, atol=1e-2))

        # All non-"l2" preprocess modes default to l2_normalize=False for embedding samplers
        for preprocess, comps in (
            ("raw", None),
            ("l2_std", None),
            ("pca", 4),
            ("l2_pca", 4),
            ("svd", 4),
            ("l2_svd", 4),
        ):
            for sampler_name in ("embedding_mixup", "embedding_jitter"):
                pipe = build_imbalance_pipeline(
                    ImbalanceConfig(
                        preprocess=preprocess,
                        pca_components=comps,
                        sampler=sampler_name,
                        seed=42,
                    ),
                    y_train=y,
                )
                self.assertFalse(
                    pipe.named_steps["sampler"].l2_normalize,
                    msg=f"{preprocess} + {sampler_name} should default l2_normalize=False",
                )

        # Under preprocess="l2", synthetic rows DO stay on the unit sphere (norm == 1.0)
        cfg_l2 = ImbalanceConfig(
            model_name="logistic_regression",
            preprocess="l2",
            sampler="embedding_jitter",
            seed=42,
        )
        pipe_l2 = build_imbalance_pipeline(cfg_l2, y_train=y)
        sampler_l2 = pipe_l2.named_steps["sampler"]
        self.assertTrue(sampler_l2.l2_normalize)
        x_feat_l2 = pipe_l2[:-2].fit_transform(x, y)
        x_res_l2, _ = sampler_l2.fit_resample(x_feat_l2, y)
        synth_norms_l2 = np.linalg.norm(x_res_l2[len(x) :], axis=1)
        np.testing.assert_allclose(synth_norms_l2, 1.0, atol=1e-5)

        # Explicit sampler_params["l2_normalize"] overrides preprocess-based default
        pipe_override = build_imbalance_pipeline(
            cfg_l2_std,
            y_train=y,
            sampler_params={"l2_normalize": True},
        )
        self.assertTrue(pipe_override.named_steps["sampler"].l2_normalize)

    def test_combined_oversampling_and_weighting_uses_pre_resampling_class_weights(self) -> None:
        x, y = self._make_imbalanced_cv_dataset(seed=83)
        expected_weights = compute_class_weights(y, strategy="effective_number", beta=0.99)

        cfg_weighted = ImbalanceConfig(
            model_name="logistic_regression",
            preprocess="l2",
            sampler="random_oversampler",
            weighting="effective_number",
            effective_beta=0.99,
            seed=42,
        )
        pipe = build_imbalance_pipeline(cfg_weighted, y_train=y)
        pipe.fit(x, y)

        clf = pipe.named_steps["classifier"]
        # After RandomOverSampler, class counts seen by estimator are balanced
        self.assertEqual(len(set(clf.fit_class_counts_.values())), 1)
        # Yet sample weights applied to estimator come from pre-resampling imbalanced y (NOT all 1s)
        sw = clf.applied_sample_weights_
        self.assertIsNotNone(sw)
        self.assertFalse(np.allclose(sw, 1.0))
        self.assertGreater(clf.applied_class_weights_[1], clf.applied_class_weights_[3])
        for cls_id, expected_w in expected_weights.items():
            self.assertAlmostEqual(clf.applied_class_weights_[cls_id], expected_w, places=12)

        # End-to-end CV: oversampling + effective_number differs materially from oversampling alone
        cfg_unweighted = ImbalanceConfig(
            model_name="logistic_regression",
            preprocess="l2",
            sampler="random_oversampler",
            weighting="unweighted",
            seed=42,
        )
        res_weighted = run_imbalance_cv(x, y, config=cfg_weighted, n_splits=3)
        res_unweighted = run_imbalance_cv(x, y, config=cfg_unweighted, n_splits=3)
        self.assertFalse(
            np.allclose(res_weighted["probabilities"], res_unweighted["probabilities"], atol=1e-4)
        )

    def test_available_models_include_merged_model_suite_and_weighted_linear_svc(self) -> None:
        models = get_available_models()
        self.assertIn("logistic_regression", models)
        self.assertIn("calibrated_linear_svc", models)
        self.assertIn("rbf_svm", models)
        self.assertIn("extra_trees", models)
        self.assertIn("lightgbm", models)

        x, y = self._make_imbalanced_cv_dataset(seed=61)
        res = run_imbalance_cv(
            x,
            y,
            config=ImbalanceConfig(
                model_name="calibrated_linear_svc",
                preprocess="l2_svd",
                pca_components=5,
                weighting="effective_number",
                sampler="none",
                seed=42,
            ),
            n_splits=3,
        )
        self.assertEqual(res["probabilities"].shape, (len(y), 7))
        np.testing.assert_allclose(res["probabilities"].sum(axis=1), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
