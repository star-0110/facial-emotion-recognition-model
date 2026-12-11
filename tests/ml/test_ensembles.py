import copy
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.ensembles import (
    BaseModelSpec,
    OOFStackingEnsemble,
    SoftVotingEnsemble,
    default_diverse_base_specs,
    evaluate_ensemble_head_validation,
    optimize_soft_voting_weights,
    run_ensemble_cv,
)
from src.ml.models import get_model_family


def _make_synthetic_dataset(
    seed: int = 7,
    counts: tuple[int, ...] = (21, 9, 9, 30, 24, 15, 12),
    dim: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(len(counts), dim))
    xs, ys = [], []
    for cls, count in enumerate(counts):
        pts = centers[cls] + 0.6 * rng.normal(size=(count, dim))
        xs.append(pts.astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


class TestBaseModelSpec(unittest.TestCase):
    def test_base_model_spec_builds_cloneable_pipeline_with_params_weighting_and_sampler(
        self,
    ) -> None:
        x, y = _make_synthetic_dataset(seed=11)
        spec = BaseModelSpec(
            name="logreg_mixup",
            model_name="logistic_regression",
            preprocess="l2",
            model_params={"C": 0.5},
            weighting="effective_number",
            effective_beta=0.99,
            sampler="embedding_mixup",
            sampler_params={"alpha": 0.3},
        )
        # Must be deep-copyable so sklearn clone and joblib serialization succeed
        copied = copy.deepcopy(spec)
        self.assertEqual(copied.name, "logreg_mixup")
        self.assertEqual(copied.to_dict()["model_params"], {"C": 0.5})

        pipe = spec.build_pipeline(seed=42, y_train=y)
        cloned_pipe = clone(pipe)
        cloned_pipe.fit(x, y)
        probs = cloned_pipe.predict_proba(x[:5])
        self.assertEqual(probs.shape, (5, 7))
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_base_model_spec_rejects_invalid_configurations(self) -> None:
        with self.assertRaises(ValueError):
            BaseModelSpec(name="", model_name="logistic_regression")
        with self.assertRaises(ValueError):
            BaseModelSpec(name="bad_model", model_name="nonexistent_model")
        with self.assertRaises(ValueError):
            BaseModelSpec(name="bad_prep", model_name="shrinkage_lda", preprocess="bogus")
        with self.assertRaises(ValueError):
            BaseModelSpec(name="missing_pca", model_name="shrinkage_lda", preprocess="l2_pca")
        with self.assertRaises(ValueError):
            BaseModelSpec(
                name="bad_weight", model_name="logistic_regression", weighting="bogus"
            )
        with self.assertRaises(ValueError):
            BaseModelSpec(
                name="bad_beta",
                model_name="logistic_regression",
                weighting="effective_number",
                effective_beta=1.5,
            )
        with self.assertRaises(ValueError):
            BaseModelSpec(
                name="bad_sampler", model_name="logistic_regression", sampler="bogus"
            )


class TestSoftVotingEnsemble(unittest.TestCase):
    def _two_specs(self) -> tuple[BaseModelSpec, BaseModelSpec]:
        return (
            BaseModelSpec(name="lda", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(
                name="logreg",
                model_name="logistic_regression",
                preprocess="l2",
                sampler="embedding_mixup",
            ),
        )

    def test_soft_voting_normalizes_weights_and_matches_weighted_average(self) -> None:
        x, y = _make_synthetic_dataset(seed=21)
        specs = self._two_specs()

        ens = SoftVotingEnsemble(specs, weights=[2.0, 6.0], seed=42)
        ens.fit(x, y)

        np.testing.assert_allclose(ens.weights_, np.array([0.25, 0.75]), atol=1e-12)
        probs = ens.predict_proba(x[:10])
        self.assertEqual(probs.shape, (10, 7))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all(probs >= 0.0))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

        # Verify independently against base estimators' predictions
        base_probs = ens.get_base_probabilities(x[:10])
        expected = 0.25 * base_probs["lda"] + 0.75 * base_probs["logreg"]
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(probs, expected, atol=1e-12)
        np.testing.assert_array_equal(ens.predict(x[:10]), np.argmax(probs, axis=1))

    def test_soft_voting_uniform_default_and_determinism(self) -> None:
        x, y = _make_synthetic_dataset(seed=22)
        specs = self._two_specs()

        ens1 = SoftVotingEnsemble(specs, seed=99).fit(x, y)
        ens2 = SoftVotingEnsemble(specs, seed=99).fit(x, y)

        np.testing.assert_allclose(ens1.weights_, np.array([0.5, 0.5]), atol=1e-12)
        np.testing.assert_allclose(
            ens1.predict_proba(x[:15]), ens2.predict_proba(x[:15]), atol=1e-12
        )

    def test_soft_voting_rejects_invalid_weights_and_specs(self) -> None:
        x, y = _make_synthetic_dataset(seed=23)
        specs = self._two_specs()

        for bad_weights in (
            [-0.5, 1.0],
            [0.0, 0.0],
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [1.0],
            [1.0, 2.0, 3.0],
            [True, False],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject weights={bad_weights}"):
                SoftVotingEnsemble(specs, weights=bad_weights).fit(x, y)

        with self.assertRaises(ValueError):
            SoftVotingEnsemble([]).fit(x, y)

        dup_specs = (
            BaseModelSpec(name="dup", model_name="shrinkage_lda"),
            BaseModelSpec(name="dup", model_name="logistic_regression"),
        )
        with self.assertRaises(ValueError):
            SoftVotingEnsemble(dup_specs).fit(x, y)


class TestOOFStackingEnsemble(unittest.TestCase):
    def _two_specs(self) -> tuple[BaseModelSpec, BaseModelSpec]:
        return (
            BaseModelSpec(
                name="lda_pca",
                model_name="shrinkage_lda",
                preprocess="l2_pca",
                pca_components=6,
            ),
            BaseModelSpec(
                name="logreg_mixup",
                model_name="logistic_regression",
                preprocess="l2",
                sampler="embedding_mixup",
            ),
        )

    def test_stacking_probability_contract_and_determinism(self) -> None:
        x, y = _make_synthetic_dataset(seed=31)
        specs = self._two_specs()

        stacker1 = OOFStackingEnsemble(specs, n_splits=3, meta_C=0.5, seed=42)
        stacker2 = clone(stacker1)
        stacker1.fit(x, y)
        stacker2.fit(x, y)

        self.assertEqual(stacker1.oof_meta_features_.shape, (x.shape[0], 2 * 7))
        self.assertTrue(np.all(np.isfinite(stacker1.oof_meta_features_)))
        self.assertEqual(len(stacker1.oof_fold_indices_), 3)
        self.assertEqual(set(stacker1.oof_fold_assignments_.tolist()), {0, 1, 2})

        probs1 = stacker1.predict_proba(x[:12])
        probs2 = stacker2.predict_proba(x[:12])
        self.assertEqual(probs1.shape, (12, 7))
        self.assertTrue(np.all(np.isfinite(probs1)))
        self.assertTrue(np.all(probs1 >= 0.0))
        np.testing.assert_allclose(probs1.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(probs1, probs2, atol=1e-12)
        np.testing.assert_array_equal(stacker1.predict(x[:12]), np.argmax(probs1, axis=1))

    def test_stacking_oof_meta_features_have_zero_fold_contamination(self) -> None:
        """Perturbing a sample in fold 0 must not change any other fold-0 sample's OOF meta-features."""
        x, y = _make_synthetic_dataset(seed=32)
        specs = self._two_specs()

        base_stacker = OOFStackingEnsemble(specs, n_splits=3, seed=42).fit(x, y)
        fold0_val = np.asarray(base_stacker.oof_fold_indices_[0], dtype=np.int64)
        self.assertGreater(fold0_val.size, 2)

        x_perturbed = x.copy()
        x_perturbed[fold0_val[0]] += 500.0
        pert_stacker = OOFStackingEnsemble(specs, n_splits=3, seed=42).fit(x_perturbed, y)

        # Fold assignment depends only on y + seed, so fold 0 indices match exactly
        self.assertEqual(base_stacker.oof_fold_indices_[0], pert_stacker.oof_fold_indices_[0])
        # Because PCA, oversampling, and classifiers for fold 0 fit strictly on complementary folds,
        # corrupting fold0_val[0] cannot alter fold0_val[1:] OOF meta-features at all.
        np.testing.assert_allclose(
            base_stacker.oof_meta_features_[fold0_val[1:]],
            pert_stacker.oof_meta_features_[fold0_val[1:]],
            atol=1e-12,
        )

    def test_stacking_oof_prevents_target_memorization_leakage(self) -> None:
        """A 1-NN memorizer gets 100% in-sample accuracy on random noise, but chance OOF accuracy."""
        rng = np.random.default_rng(33)
        n_per_class = 15
        x_noise = rng.normal(size=(7 * n_per_class, 10)).astype(np.float32)
        y_noise = np.repeat(np.arange(7, dtype=np.int64), n_per_class)

        specs = (
            BaseModelSpec(
                name="knn1",
                model_name="cosine_knn",
                preprocess="l2",
                model_params={"n_neighbors": 1},
            ),
            BaseModelSpec(name="lda", model_name="shrinkage_lda", preprocess="raw"),
        )
        stacker = OOFStackingEnsemble(specs, n_splits=3, seed=42).fit(x_noise, y_noise)

        knn_oof_preds = np.argmax(stacker.oof_meta_features_[:, :7], axis=1)
        oof_acc = float(np.mean(knn_oof_preds == y_noise))
        # In-sample 1-NN would achieve 1.00; strictly OOF on pure noise must stay near chance (~1/7)
        self.assertLess(oof_acc, 0.35)

        # Final refitted 1-NN on full X should still exist and produce valid test-time probabilities
        probs = stacker.predict_proba(x_noise[:8])
        self.assertEqual(probs.shape, (8, 7))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


class TestEnsembleCVAndDefaults(unittest.TestCase):
    def test_nested_outer_cv_for_stacking_has_zero_outer_fold_leakage(self) -> None:
        x, y = _make_synthetic_dataset(seed=41, counts=(24, 12, 12, 30, 24, 18, 15))
        specs = (
            BaseModelSpec(name="lda", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(
                name="logreg",
                model_name="logistic_regression",
                preprocess="l2",
                sampler="embedding_mixup",
            ),
        )
        stacker = OOFStackingEnsemble(specs, n_splits=2, seed=42)
        cv_base = run_ensemble_cv(x, y, stacker, n_splits=3, seed=42)

        self.assertEqual(cv_base["probabilities"].shape, (x.shape[0], 7))
        self.assertTrue(np.all(np.isfinite(cv_base["probabilities"])))
        np.testing.assert_allclose(cv_base["probabilities"].sum(axis=1), 1.0, atol=1e-12)
        self.assertEqual(len(cv_base["fold_indices"]), 3)

        # Perturb one sample in outer fold 0; other samples in outer fold 0 must be identical
        outer0 = np.asarray(cv_base["fold_indices"][0], dtype=np.int64)
        x_pert = x.copy()
        x_pert[outer0[0]] += 500.0
        cv_pert = run_ensemble_cv(x_pert, y, stacker, n_splits=3, seed=42)
        np.testing.assert_allclose(
            cv_base["probabilities"][outer0[1:]],
            cv_pert["probabilities"][outer0[1:]],
            atol=1e-12,
        )

    def test_default_diverse_base_specs_span_multiple_families_and_run_in_ensembles(
        self,
    ) -> None:
        specs = default_diverse_base_specs(seed=42)
        self.assertGreaterEqual(len(specs), 3)
        families = {get_model_family(spec.model_name) for spec in specs}
        self.assertGreaterEqual(len(families), 3)

        x, y = _make_synthetic_dataset(seed=42, counts=(21, 12, 12, 27, 21, 15, 12), dim=16)
        voting = SoftVotingEnsemble(specs, seed=42).fit(x, y)
        probs = voting.predict_proba(x[:6])
        self.assertEqual(probs.shape, (6, 7))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    def test_head_validation_and_weight_optimization(self) -> None:
        x, y = _make_synthetic_dataset(seed=43, counts=(24, 12, 12, 30, 24, 18, 15))
        n = x.shape[0]
        # Stratified-ish split ensuring all classes appear in head_train
        val_idx = list(range(0, n, 5))
        val_set = set(val_idx)
        train_idx = [i for i in range(n) if i not in val_set]

        specs = (
            BaseModelSpec(name="lda", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(name="logreg", model_name="logistic_regression", preprocess="l2"),
        )
        ens = SoftVotingEnsemble(specs, seed=42)
        head_res = evaluate_ensemble_head_validation(
            x,
            y,
            train_idx,
            val_idx,
            ens,
            postprocess_method="temperature+logit_bias",
            postprocess_n_splits=3,
            seed=42,
        )
        self.assertEqual(head_res["probabilities"].shape, (len(val_idx), 7))
        self.assertEqual(head_res["raw_probabilities"].shape, (len(val_idx), 7))
        self.assertIn("macro_f1", head_res["metrics"])
        self.assertIn("macro_f1", head_res["raw_metrics"])

        # Independent weight optimization check: strong vs uniform model
        y_opt = np.tile(np.arange(7, dtype=np.int64), 10)
        good_probs = np.full((70, 7), 0.02, dtype=np.float64)
        good_probs[np.arange(70), y_opt] = 0.88
        weak_probs = np.full((70, 7), 1.0 / 7.0, dtype=np.float64)
        weights = optimize_soft_voting_weights([weak_probs, good_probs], y_opt)
        self.assertEqual(weights.shape, (2,))
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12)
        self.assertGreater(weights[1], weights[0])


if __name__ == "__main__":
    unittest.main()
