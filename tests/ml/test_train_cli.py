import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import default_label_map, load_artifact
from src.ml.evaluation import compute_metrics


def _create_synthetic_project(
    root: Path,
    *,
    seed: int = 202,
    dim: int = 12,
    scramble_test: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = (24, 12, 12, 30, 24, 18, 15)
    centers = rng.normal(size=(7, dim))
    xs, ys = [], []
    for cls, count in enumerate(counts):
        pts = centers[cls] + 0.65 * rng.normal(size=(count, dim))
        xs.append(pts.astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    train_x = np.vstack(xs)
    train_y = np.concatenate(ys)
    n_train = train_x.shape[0]

    # Distinct clean test set drawn from the same synthetic distribution (+ distinct offset rows)
    test_xs, test_ys = [], []
    for cls in range(7):
        pts = centers[cls] + 0.7 * rng.normal(size=(4, dim)) + 0.05
        test_xs.append(pts.astype(np.float32))
        test_ys.append(np.full(4, cls, dtype=np.int64))
    test_x = np.vstack(test_xs)
    test_y = np.concatenate(test_ys)
    if scramble_test:
        test_x = rng.normal(loc=50.0, scale=5.0, size=test_x.shape).astype(np.float32)
        test_y = (test_y + 3) % 7

    emb_dir = root / "outputs" / "embeddings" / "harmonized"
    emb_dir.mkdir(parents=True)
    np.save(emb_dir / "train_embeddings.npy", train_x)
    np.save(emb_dir / "train_labels.npy", train_y)
    np.save(emb_dir / "test_embeddings.npy", test_x)
    np.save(emb_dir / "test_labels.npy", test_y)

    dedup_indices = list(range(n_train))
    test_clean_indices = list(range(21))
    # Ensure head_train and head_val both have every class represented
    head_val = []
    head_train = []
    offset = 0
    for count in counts:
        idx_block = list(range(offset, offset + count))
        head_val.extend(idx_block[:3])
        head_train.extend(idx_block[3:])
        offset += count

    (root / "outputs" / "train_dedup_indices.json").write_text(
        json.dumps(dedup_indices), encoding="utf-8"
    )
    (root / "outputs" / "test_clean_indices.json").write_text(
        json.dumps(test_clean_indices), encoding="utf-8"
    )
    (root / "outputs" / "label_map.json").write_text(
        json.dumps(default_label_map(), indent=2), encoding="utf-8"
    )
    head_dir = root / "outputs" / "head"
    head_dir.mkdir(parents=True)
    (head_dir / "split_indices.json").write_text(
        json.dumps({"train_indices": head_train, "val_indices": head_val}),
        encoding="utf-8",
    )
    return train_x, train_y, test_x[test_clean_indices], test_y[test_clean_indices]


_FAST_BASE_MODELS_JSON = json.dumps(
    [
        {"name": "lda_raw", "model_name": "shrinkage_lda", "preprocess": "raw"},
        {
            "name": "logreg_mixup",
            "model_name": "logistic_regression",
            "preprocess": "l2",
            "sampler": "embedding_mixup",
        },
        {
            "name": "svc_l2",
            "model_name": "calibrated_linear_svc",
            "preprocess": "l2",
            "model_params": {"C": 1.0, "cv": 2},
        },
    ]
)


class TestTrainCLI(unittest.TestCase):
    def test_end_to_end_cli_runs_single_test_clean_pass_and_saves_loadable_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, test_clean_x, test_clean_y = _create_synthetic_project(root, seed=202)
            artifact_dir = root / "outputs" / "ml"
            summary_path = artifact_dir / "train_summary.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_train.py"),
                    "--project-root",
                    str(root),
                    "--mode",
                    "harmonized",
                    "--standalone-model",
                    "shrinkage_lda",
                    "--standalone-preprocess",
                    "raw",
                    "--base-models-json",
                    _FAST_BASE_MODELS_JSON,
                    "--postprocess",
                    "temperature+logit_bias",
                    "--n-splits",
                    "3",
                    "--stacking-splits",
                    "2",
                    "--optimize-soft-voting-weights",
                    "--seed",
                    "42",
                    "--artifact-dir",
                    str(artifact_dir),
                    "--output-summary",
                    str(summary_path),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stderr}")
            self.assertTrue(summary_path.is_file())

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            meta = summary["metadata"]
            self.assertEqual(meta["mode"], "harmonized")
            self.assertEqual(meta["test_clean_eval_passes"], 1)
            self.assertEqual(meta["test_rows_clean"], test_clean_x.shape[0])

            # CV comparison includes standalone + both ensembles with cross-fitted OOF post-processing
            cv_cmp = summary["cv_comparison"]
            for key in ("standalone", "soft_voting_ensemble", "oof_stacking_ensemble"):
                self.assertIn(key, cv_cmp)
                self.assertEqual(cv_cmp[key]["evaluation_mode"], "cross_fitted_oof")
                self.assertIn("macro_f1", cv_cmp[key]["before"])
                self.assertIn("macro_f1", cv_cmp[key]["after"])
                self.assertIn("ece", cv_cmp[key]["calibration_reliability"])

            # Head validation 1:1 comparison present for all three candidates
            head_cmp = summary["head_val_comparison"]
            for key in ("standalone", "soft_voting_ensemble", "oof_stacking_ensemble"):
                self.assertIn(key, head_cmp)
                self.assertIn("macro_f1", head_cmp[key]["metrics"])
                self.assertIn("macro_f1", head_cmp[key]["raw_metrics"])

            # Winning ensemble selected strictly by CV OOF Macro-F1
            sv_f1 = cv_cmp["soft_voting_ensemble"]["after"]["macro_f1"]
            st_f1 = cv_cmp["oof_stacking_ensemble"]["after"]["macro_f1"]
            winning_ens = summary["selection"]["winning_ensemble"]
            self.assertIn(winning_ens, ("soft_voting_ensemble", "oof_stacking_ensemble"))
            if sv_f1 > st_f1 + 1e-12:
                self.assertEqual(winning_ens, "soft_voting_ensemble")
            elif st_f1 > sv_f1 + 1e-12:
                self.assertEqual(winning_ens, "oof_stacking_ensemble")

            # Single-pass test_clean evaluation metrics & calibration reliability schema
            test_eval = summary["test_clean_evaluation"]
            self.assertIsNotNone(test_eval)
            for role in ("standalone", "ensemble"):
                block = test_eval[role]["postprocessed"]
                for metric_key in (
                    "accuracy",
                    "macro_f1",
                    "excl_neutral_accuracy",
                    "excl_neutral_macro_f1",
                    "per_class_recall",
                    "disgust_recall",
                    "fear_recall",
                    "confusion_matrix",
                ):
                    self.assertIn(metric_key, block)
                self.assertEqual(len(block["confusion_matrix"]), 7)
                self.assertIn("log_loss", test_eval[role]["postprocessed_extra"])
                rel = test_eval[role]["postprocessed_extra"]["calibration_reliability"]
                self.assertIn("ece", rel)
                self.assertIn("bin_counts", rel)

            # Saved compressed artifacts round-trip and match recorded test_clean metrics identically
            for role, art_name in (
                ("standalone", "best_standalone.joblib"),
                ("ensemble", "best_ensemble.joblib"),
            ):
                art_path = artifact_dir / art_name
                self.assertTrue(art_path.is_file())
                loaded = load_artifact(
                    art_path,
                    expected_label_map=default_label_map(),
                    expected_mode="harmonized",
                    expected_embedding_dim=12,
                )
                replayed_preds = loaded.predict(test_clean_x, apply_postprocess=True)
                replayed_metrics = compute_metrics(test_clean_y, replayed_preds)
                self.assertAlmostEqual(
                    replayed_metrics["macro_f1"],
                    test_eval[role]["postprocessed"]["macro_f1"],
                    places=12,
                )
                self.assertEqual(
                    replayed_metrics["confusion_matrix"],
                    test_eval[role]["postprocessed"]["confusion_matrix"],
                )

    def test_skip_test_eval_and_zero_test_clean_leakage_into_training_or_selection(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            root_a, root_b = Path(tmp_a), Path(tmp_b)
            train_x, _, _, _ = _create_synthetic_project(root_a, seed=303, scramble_test=False)
            _create_synthetic_project(root_b, seed=303, scramble_test=True)

            for root, skip_flag in ((root_a, True), (root_b, False)):
                cmd = [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_train.py"),
                    "--project-root",
                    str(root),
                    "--base-models-json",
                    _FAST_BASE_MODELS_JSON,
                    "--n-splits",
                    "3",
                    "--stacking-splits",
                    "2",
                    "--seed",
                    "42",
                ]
                if skip_flag:
                    cmd.append("--skip-test-eval")
                proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stderr}")

            sum_a = json.loads(
                (root_a / "outputs" / "ml" / "train_summary.json").read_text(encoding="utf-8")
            )
            sum_b = json.loads(
                (root_b / "outputs" / "ml" / "train_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(sum_a["metadata"]["test_clean_eval_passes"], 0)
            self.assertIsNone(sum_a["test_clean_evaluation"])
            self.assertEqual(sum_b["metadata"]["test_clean_eval_passes"], 1)

            # Training, CV, and model selection must be 100% invariant to test_clean contents
            self.assertEqual(sum_a["selection"], sum_b["selection"])
            self.assertEqual(sum_a["cv_comparison"], sum_b["cv_comparison"])
            ens_a = load_artifact(root_a / "outputs" / "ml" / "best_ensemble.joblib")
            ens_b = load_artifact(root_b / "outputs" / "ml" / "best_ensemble.joblib")
            np.testing.assert_allclose(
                ens_a.predict_proba(train_x[:10]),
                ens_b.predict_proba(train_x[:10]),
                atol=1e-12,
            )

    def test_single_pass_guard_blocks_second_test_clean_evaluation(self) -> None:
        from scripts.ml_train import SinglePassTestEvaluator

        rng = np.random.default_rng(7)
        x_test = rng.normal(size=(14, 6)).astype(np.float32)
        y_test = np.tile(np.arange(7, dtype=np.int64), 2)

        class _DummyBundle:
            def predict_proba(self, x, *, apply_postprocess=True):
                del apply_postprocess
                return np.full((x.shape[0], 7), 1.0 / 7.0, dtype=np.float64)

            def predict(self, x, *, apply_postprocess=True):
                del apply_postprocess
                return np.zeros(x.shape[0], dtype=np.int64)

        guard = SinglePassTestEvaluator(x_test, y_test, n_bins=5)
        self.assertEqual(guard.eval_passes, 0)
        res = guard.evaluate({"dummy": _DummyBundle()})
        self.assertEqual(guard.eval_passes, 1)
        self.assertIn("dummy", res)
        with self.assertRaisesRegex(RuntimeError, "single"):
            guard.evaluate({"dummy": _DummyBundle()})

    def test_single_pass_evaluator_calls_estimator_predict_proba_strictly_once_per_bundle(
        self,
    ) -> None:
        from scripts.ml_train import SinglePassTestEvaluator
        from src.ml.artifacts import ArtifactBundle
        from src.ml.postprocess import PostprocessPipeline

        rng = np.random.default_rng(13)
        x_test = rng.normal(size=(28, 6)).astype(np.float32)
        y_test = np.tile(np.arange(7, dtype=np.int64), 4)

        raw_logits = rng.normal(size=(28, 7))
        raw_logits[np.arange(28), y_test] += 1.2
        raw_logits -= raw_logits.max(axis=1, keepdims=True)
        fixed_probs = np.exp(raw_logits)
        fixed_probs /= fixed_probs.sum(axis=1, keepdims=True)

        class _CountingEstimator:
            def __init__(self, probs: np.ndarray) -> None:
                self.classes_ = np.arange(7, dtype=np.int64)
                self._probs = probs
                self.calls = 0

            def predict_proba(self, x: np.ndarray) -> np.ndarray:
                self.calls += 1
                return self._probs[: x.shape[0]].copy()

        est_with_pp = _CountingEstimator(fixed_probs)
        post = PostprocessPipeline(method="temperature+logit_bias").fit(fixed_probs, y_test)
        bundle_with_pp = ArtifactBundle(
            estimator=est_with_pp,
            postprocess=post,
            metadata={
                "artifact_type": "standalone",
                "model_name": "counting_est",
                "rafdb_mode": "harmonized",
                "embedding_dim": 6,
                "preprocess": "raw",
                "label_map": default_label_map(),
            },
        )

        est_no_pp = _CountingEstimator(fixed_probs)
        bundle_no_pp = ArtifactBundle(
            estimator=est_no_pp,
            postprocess=None,
            metadata={
                "artifact_type": "standalone",
                "model_name": "counting_est",
                "rafdb_mode": "harmonized",
                "embedding_dim": 6,
                "preprocess": "raw",
                "label_map": default_label_map(),
            },
        )

        evaluator = SinglePassTestEvaluator(x_test, y_test, n_bins=5)
        res = evaluator.evaluate({"with_pp": bundle_with_pp, "no_pp": bundle_no_pp})
        self.assertEqual(est_with_pp.calls, 1)
        self.assertEqual(est_no_pp.calls, 1)

        # Verify raw and postprocessed metrics match independent computations
        expected_raw = compute_metrics(y_test, np.argmax(fixed_probs, axis=1))
        expected_post = compute_metrics(y_test, post.predict(fixed_probs))
        self.assertEqual(res["with_pp"]["raw"]["confusion_matrix"], expected_raw["confusion_matrix"])
        self.assertEqual(
            res["with_pp"]["postprocessed"]["confusion_matrix"],
            expected_post["confusion_matrix"],
        )
        self.assertEqual(res["no_pp"]["raw"]["confusion_matrix"], expected_raw["confusion_matrix"])
        self.assertEqual(
            res["no_pp"]["postprocessed"]["confusion_matrix"], expected_raw["confusion_matrix"]
        )

    def test_soft_voting_weight_optimization_has_zero_cross_fold_leakage(self) -> None:
        from scripts.ml_train import _run_soft_voting_cv
        from src.ml.ensembles import BaseModelSpec

        rng = np.random.default_rng(91)
        counts = (24, 12, 12, 30, 24, 18, 15)
        dim = 10
        centers = rng.normal(loc=0.0, scale=1.5, size=(7, dim))
        xs, ys = [], []
        for cls, count in enumerate(counts):
            xs.append((centers[cls] + 0.9 * rng.normal(size=(count, dim))).astype(np.float32))
            ys.append(np.full(count, cls, dtype=np.int64))
        x = np.vstack(xs)
        y = np.concatenate(ys)

        specs = (
            BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(name="logreg_raw", model_name="logistic_regression", preprocess="raw"),
            BaseModelSpec(
                name="knn_l2",
                model_name="cosine_knn",
                preprocess="l2",
                model_params={"n_neighbors": 5},
            ),
        )

        # 1. Feature perturbation inside outer fold 0 must not change fold 0 weights
        #    or predictions for unperturbed samples in outer fold 0.
        base_cv, _ = _run_soft_voting_cv(
            x,
            y,
            specs,
            auxiliary_datasets=(),
            explicit_weights=None,
            optimize_weights=True,
            n_splits=3,
            seed=42,
        )
        fold0 = np.asarray(base_cv["fold_indices"][0], dtype=np.int64)
        self.assertGreater(fold0.size, 10)
        mutated_slice = fold0[: fold0.size // 2]
        untouched_slice = fold0[fold0.size // 2 :]

        x_feat_pert = x.copy()
        x_feat_pert[mutated_slice] = rng.normal(
            loc=500.0, scale=100.0, size=(mutated_slice.size, dim)
        ).astype(np.float32)

        pert_cv, _ = _run_soft_voting_cv(
            x_feat_pert,
            y,
            specs,
            auxiliary_datasets=(),
            explicit_weights=None,
            optimize_weights=True,
            n_splits=3,
            seed=42,
        )
        self.assertEqual(base_cv["fold_indices"][0], pert_cv["fold_indices"][0])
        np.testing.assert_allclose(
            base_cv["probabilities"][untouched_slice],
            pert_cv["probabilities"][untouched_slice],
            atol=1e-12,
        )
        self.assertIn("fold_weights", base_cv)
        np.testing.assert_allclose(
            base_cv["fold_weights"][0],
            pert_cv["fold_weights"][0],
            atol=1e-12,
        )

        # 2. Label perturbation inside outer fold 0 (with fixed outer fold partition) must have
        #    zero effect on fold 0's nested-optimized weights or base/blended predictions.
        n = x.shape[0]
        fixed_outer_folds = []
        for val_list in base_cv["fold_indices"]:
            val_arr = np.asarray(val_list, dtype=np.int64)
            mask = np.ones(n, dtype=bool)
            mask[val_arr] = False
            fixed_outer_folds.append((np.flatnonzero(mask), val_arr))

        y_label_pert = y.copy()
        y_label_pert[fold0] = (y_label_pert[fold0] + 1) % 7
        label_pert_cv, _ = _run_soft_voting_cv(
            x,
            y_label_pert,
            specs,
            auxiliary_datasets=(),
            explicit_weights=None,
            optimize_weights=True,
            n_splits=3,
            seed=42,
            outer_folds=fixed_outer_folds,
        )
        np.testing.assert_allclose(
            base_cv["fold_weights"][0],
            label_pert_cv["fold_weights"][0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            base_cv["probabilities"][fold0],
            label_pert_cv["probabilities"][fold0],
            atol=1e-12,
        )

    def test_shared_ensembles_cv_shares_base_fits_and_head_val_has_zero_leakage(self) -> None:
        from unittest import mock

        from scripts.ml_train import (
            _evaluate_shared_ensembles_head_validation,
            _run_shared_ensembles_cv,
        )
        from src.ml.ensembles import BaseModelSpec

        rng = np.random.default_rng(107)
        counts = (24, 12, 12, 30, 24, 18, 15)
        dim = 10
        centers = rng.normal(loc=0.0, scale=1.5, size=(7, dim))
        xs, ys = [], []
        for cls, count in enumerate(counts):
            xs.append((centers[cls] + 0.85 * rng.normal(size=(count, dim))).astype(np.float32))
            ys.append(np.full(count, cls, dtype=np.int64))
        x = np.vstack(xs)
        y = np.concatenate(ys)

        specs = (
            BaseModelSpec(name="lda_raw", model_name="shrinkage_lda", preprocess="raw"),
            BaseModelSpec(name="logreg_l2", model_name="logistic_regression", preprocess="l2"),
        )

        # Verify shared CV fits base pipelines strictly n_splits * (inner_splits + 1) * M times
        orig_build = BaseModelSpec.build_pipeline
        build_count = {"n": 0}

        def _counting_build(spec_self, *args, **kwargs):
            build_count["n"] += 1
            return orig_build(spec_self, *args, **kwargs)

        with mock.patch.object(BaseModelSpec, "build_pipeline", autospec=True, side_effect=_counting_build):
            shared = _run_shared_ensembles_cv(
                x,
                y,
                specs,
                optimize_weights=True,
                stacking_meta_c=1.0,
                n_splits=3,
                inner_splits=2,
                seed=42,
                include_stacking=True,
            )
        # 3 outer folds * (2 inner folds + 1 outer refit) * 2 base models = 18 fits total for BOTH ensembles
        self.assertEqual(build_count["n"], 3 * (2 + 1) * len(specs))
        self.assertIn("soft_voting_cv", shared)
        self.assertIn("stacking_cv", shared)
        self.assertEqual(shared["soft_voting_cv"]["probabilities"].shape, (x.shape[0], 7))
        self.assertEqual(shared["stacking_cv"]["probabilities"].shape, (x.shape[0], 7))

        # Verify head_val_comparison fits weights, meta-learner, and post-processing strictly inside head_train
        head_val, head_train = [], []
        offset = 0
        for count in counts:
            block = list(range(offset, offset + count))
            head_val.extend(block[:3])
            head_train.extend(block[3:])
            offset += count

        hv_base = _evaluate_shared_ensembles_head_validation(
            x,
            y,
            head_train,
            head_val,
            specs,
            auxiliary_datasets=(),
            explicit_weights=None,
            optimize_weights=True,
            stacking_meta_c=1.0,
            postprocess_method="temperature+logit_bias",
            postprocess_n_splits=3,
            inner_splits=2,
            seed=42,
        )

        # Scramble head_val labels AND half of head_val features; unmutated head_val predictions
        # and fitted post-processing parameters must be 100% unchanged.
        x_pert = x.copy()
        y_pert = y.copy()
        hv_arr = np.asarray(head_val, dtype=np.int64)
        half = hv_arr.size // 2
        x_pert[hv_arr[:half]] += 500.0
        y_pert[hv_arr] = (y_pert[hv_arr] + 2) % 7

        hv_pert = _evaluate_shared_ensembles_head_validation(
            x_pert,
            y_pert,
            head_train,
            head_val,
            specs,
            auxiliary_datasets=(),
            explicit_weights=None,
            optimize_weights=True,
            stacking_meta_c=1.0,
            postprocess_method="temperature+logit_bias",
            postprocess_n_splits=3,
            inner_splits=2,
            seed=42,
        )
        for key in ("soft_voting_ensemble", "oof_stacking_ensemble"):
            self.assertEqual(
                hv_base[key]["postprocess_params"], hv_pert[key]["postprocess_params"]
            )
            np.testing.assert_allclose(
                hv_base[key]["raw_probabilities"][half:],
                hv_pert[key]["raw_probabilities"][half:],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                hv_base[key]["probabilities"][half:],
                hv_pert[key]["probabilities"][half:],
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
