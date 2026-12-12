from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.data import CLASS_NAMES
from src.ml.reporting import (
    DL_REFERENCE_BASELINES,
    generate_report,
    load_imbalance_study,
    load_mode_ablation,
    load_pca_ablation,
    load_train_summary,
    plot_ablation_curves,
    plot_calibration_reliability,
    plot_confusion_matrix,
    plot_imbalance_comparison,
    plot_model_comparison,
    plot_per_class_recall_heatmap,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(test_case: unittest.TestCase, path: Path) -> None:
    test_case.assertTrue(path.is_file(), f"Expected PNG file to exist: {path}")
    raw = path.read_bytes()
    test_case.assertGreater(len(raw), 1000, f"PNG file unexpectedly small: {path}")
    test_case.assertTrue(raw.startswith(PNG_MAGIC), f"Invalid PNG magic bytes in {path}")


def _make_metrics(
    *,
    accuracy: float,
    macro_f1: float,
    excl_neutral_accuracy: float,
    excl_neutral_macro_f1: float,
    disgust_recall: float,
    fear_recall: float,
    scale: int = 10,
) -> dict[str, Any]:
    per_class = {
        "anger": 0.78,
        "disgust": disgust_recall,
        "fear": fear_recall,
        "happiness": 0.90,
        "neutral": 0.99,
        "sadness": 0.69,
        "surprise": 0.72,
    }
    cm = []
    for row_idx, cls_name in enumerate(CLASS_NAMES):
        row = [scale // 5] * len(CLASS_NAMES)
        diag = max(1, int(round(per_class[cls_name] * scale * 5)))
        row[row_idx] = diag
        cm.append(row)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "excl_neutral_accuracy": excl_neutral_accuracy,
        "excl_neutral_macro_f1": excl_neutral_macro_f1,
        "per_class_recall": per_class,
        "disgust_recall": disgust_recall,
        "fear_recall": fear_recall,
        "confusion_matrix": cm,
    }


def _make_calibration_reliability(
    *, ece: float = 0.04, mce: float = 0.11
) -> dict[str, Any]:
    return {
        "n_bins": 5,
        "ece": ece,
        "mce": mce,
        "bin_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "bin_counts": [0, 12, 35, 80, 140],
        "bin_confidences": [None, 0.31, 0.51, 0.72, 0.91],
        "bin_accuracies": [None, 0.25, 0.48, 0.70, 0.93],
    }


def make_synthetic_mode_ablation() -> dict[str, Any]:
    runs = []
    mode_offsets = {
        "harmonized": 0.0,
        "raw": 0.005,
        "tightface": -0.025,
        "degraded": -0.06,
    }
    models = [
        ("logistic_regression", "linear", 0.675, 0.20, 0.29),
        ("shrinkage_lda", "discriminant", 0.721, 0.46, 0.48),
        ("cosine_knn", "instance_based", 0.546, 0.09, 0.37),
    ]
    for mode, delta in mode_offsets.items():
        for model_name, family, base_f1, d_rec, f_rec in models:
            f1 = round(base_f1 + delta, 4)
            runs.append(
                {
                    "run_id": f"{mode}__l2__{model_name}__default",
                    "mode": mode,
                    "preprocess": "l2",
                    "pca_components": None,
                    "model_name": model_name,
                    "model_family": family,
                    "model_params": {},
                    "train_rows_dedup": 16374,
                    "test_rows_clean": 3625,
                    "test_clean_used": False,
                    "cv_oof": _make_metrics(
                        accuracy=round(0.81 + delta, 4),
                        macro_f1=f1,
                        excl_neutral_accuracy=round(0.75 + delta, 4),
                        excl_neutral_macro_f1=round(f1 - 0.045, 4),
                        disgust_recall=max(0.01, round(d_rec + delta, 4)),
                        fear_recall=max(0.01, round(f_rec + delta, 4)),
                    ),
                    "head_validation": None,
                    "elapsed_seconds": 5.0,
                }
            )
    return {
        "metadata": {
            "seed": 42,
            "n_splits": 5,
            "modes": list(mode_offsets.keys()),
            "models": [m[0] for m in models],
            "preprocess": ["l2"],
            "class_names": list(CLASS_NAMES),
            "num_runs": len(runs),
        },
        "runs": runs,
    }


def make_synthetic_pca_ablation() -> dict[str, Any]:
    family_models = [
        ("logistic_regression", "linear", 0.675, 0.20, 0.29),
        ("calibrated_linear_svc", "linear", 0.709, 0.28, 0.34),
        ("rbf_svm", "kernel", 0.730, 0.41, 0.47),
        ("shrinkage_lda", "discriminant", 0.724, 0.46, 0.50),
        ("cosine_knn", "instance_based", 0.546, 0.09, 0.37),
        ("extra_trees", "bagging_ensemble", 0.484, 0.02, 0.09),
        ("lightgbm", "boosting_ensemble", 0.632, 0.12, 0.26),
    ]
    preprocess_grid = [
        ("raw", None, 0.002),
        ("l2", None, 0.0),
        ("l2_pca", 128, -0.015),
        ("l2_svd", 128, -0.012),
    ]
    runs = []
    for model_name, family, base_f1, d_rec, f_rec in family_models:
        for prep, pca_k, delta in preprocess_grid:
            f1 = round(base_f1 + delta, 4)
            runs.append(
                {
                    "run_id": f"harmonized__{prep}__{model_name}__default",
                    "mode": "harmonized",
                    "preprocess": prep,
                    "pca_components": pca_k,
                    "model_name": model_name,
                    "model_family": family,
                    "model_params": {},
                    "train_rows_dedup": 16374,
                    "test_rows_clean": 3625,
                    "test_clean_used": False,
                    "cv_oof": _make_metrics(
                        accuracy=round(0.80 + delta, 4),
                        macro_f1=f1,
                        excl_neutral_accuracy=round(0.74 + delta, 4),
                        excl_neutral_macro_f1=round(f1 - 0.045, 4),
                        disgust_recall=max(0.01, round(d_rec + delta, 4)),
                        fear_recall=max(0.01, round(f_rec + delta, 4)),
                    ),
                    "head_validation": None,
                    "elapsed_seconds": 10.0,
                }
            )
    return {
        "metadata": {
            "seed": 42,
            "n_splits": 5,
            "modes": ["harmonized"],
            "models": [m[0] for m in family_models],
            "preprocess": ["raw", "l2", "l2_pca", "l2_svd"],
            "pca_components": [128],
            "class_names": list(CLASS_NAMES),
            "num_runs": len(runs),
        },
        "runs": runs,
    }


def make_synthetic_imbalance_study() -> dict[str, Any]:
    before_base = _make_metrics(
        accuracy=0.8195,
        macro_f1=0.6748,
        excl_neutral_accuracy=0.7613,
        excl_neutral_macro_f1=0.6255,
        disgust_recall=0.1972,
        fear_recall=0.2877,
    )
    specs = [
        ("unweighted__none__none", "baseline", "unweighted", "none", "none", before_base, before_base, 0.56, 0.56),
        (
            "unweighted__none__temperature+logit_bias",
            "baseline",
            "unweighted",
            "none",
            "temperature+logit_bias",
            before_base,
            _make_metrics(
                accuracy=0.8240,
                macro_f1=0.7160,
                excl_neutral_accuracy=0.7680,
                excl_neutral_macro_f1=0.6710,
                disgust_recall=0.4100,
                fear_recall=0.4400,
            ),
            0.56,
            0.50,
        ),
        (
            "balanced__none__none",
            "weighting",
            "balanced",
            "none",
            "none",
            _make_metrics(
                accuracy=0.7980,
                macro_f1=0.7080,
                excl_neutral_accuracy=0.7350,
                excl_neutral_macro_f1=0.6620,
                disgust_recall=0.5100,
                fear_recall=0.5200,
            ),
            _make_metrics(
                accuracy=0.7980,
                macro_f1=0.7080,
                excl_neutral_accuracy=0.7350,
                excl_neutral_macro_f1=0.6620,
                disgust_recall=0.5100,
                fear_recall=0.5200,
            ),
            0.62,
            0.62,
        ),
        (
            "unweighted__adasyn__logit_bias",
            "oversampling",
            "unweighted",
            "adasyn",
            "logit_bias",
            _make_metrics(
                accuracy=0.8050,
                macro_f1=0.7010,
                excl_neutral_accuracy=0.7420,
                excl_neutral_macro_f1=0.6550,
                disgust_recall=0.3900,
                fear_recall=0.4000,
            ),
            _make_metrics(
                accuracy=0.8210,
                macro_f1=0.7208,
                excl_neutral_accuracy=0.7640,
                excl_neutral_macro_f1=0.6791,
                disgust_recall=0.4448,
                fear_recall=0.4351,
            ),
            0.59,
            0.52,
        ),
        (
            "unweighted__smote_tomek__logit_bias",
            "undersampling_hybrid",
            "unweighted",
            "smote_tomek",
            "logit_bias",
            _make_metrics(
                accuracy=0.8010,
                macro_f1=0.6980,
                excl_neutral_accuracy=0.7390,
                excl_neutral_macro_f1=0.6510,
                disgust_recall=0.4200,
                fear_recall=0.4500,
            ),
            _make_metrics(
                accuracy=0.8160,
                macro_f1=0.7145,
                excl_neutral_accuracy=0.7580,
                excl_neutral_macro_f1=0.6695,
                disgust_recall=0.4650,
                fear_recall=0.4700,
            ),
            0.60,
            0.53,
        ),
    ]
    runs = []
    for run_id, arm_cat, weighting, sampler, postprocess, before, after, b_ll, a_ll in specs:
        runs.append(
            {
                "run_id": run_id,
                "arm_category": arm_cat,
                "weighting": weighting,
                "sampler": sampler,
                "postprocess": postprocess,
                "calibrator": "temperature" if "temperature" in postprocess else "none",
                "adjustment": "logit_bias" if "logit_bias" in postprocess else "none",
                "evaluation_mode": "cross_fitted_oof",
                "before": before,
                "after": after,
                "delta": {
                    "macro_f1": round(after["macro_f1"] - before["macro_f1"], 4),
                    "excl_neutral_macro_f1": round(
                        after["excl_neutral_macro_f1"] - before["excl_neutral_macro_f1"], 4
                    ),
                    "disgust_recall": round(
                        after["disgust_recall"] - before["disgust_recall"], 4
                    ),
                    "fear_recall": round(after["fear_recall"] - before["fear_recall"], 4),
                    "accuracy": round(after["accuracy"] - before["accuracy"], 4),
                },
                "before_log_loss": b_ll,
                "after_log_loss": a_ll,
            }
        )
    return {
        "metadata": {
            "seed": 42,
            "mode": "harmonized",
            "model": "logistic_regression",
            "preprocess": "l2",
            "n_splits": 5,
            "train_rows_dedup": 16374,
            "test_rows_clean": 3625,
            "class_names": list(CLASS_NAMES),
        },
        "best_by_macro_f1": {
            "run_id": "unweighted__adasyn__logit_bias",
            "arm_category": "oversampling",
            "weighting": "unweighted",
            "sampler": "adasyn",
            "postprocess": "logit_bias",
            "after_macro_f1": 0.7208,
            "after_excl_neutral_macro_f1": 0.6791,
            "after_disgust_recall": 0.4448,
            "after_fear_recall": 0.4351,
        },
        "runs": runs,
    }


def make_synthetic_train_summary(*, include_test_clean: bool = True) -> dict[str, Any]:
    def _cv_candidate(raw_f1: float, after_f1: float, d_rec: float, f_rec: float) -> dict[str, Any]:
        before = _make_metrics(
            accuracy=0.830,
            macro_f1=raw_f1,
            excl_neutral_accuracy=0.774,
            excl_neutral_macro_f1=round(raw_f1 - 0.044, 4),
            disgust_recall=round(d_rec - 0.03, 4),
            fear_recall=round(f_rec - 0.03, 4),
        )
        after = _make_metrics(
            accuracy=0.836,
            macro_f1=after_f1,
            excl_neutral_accuracy=0.781,
            excl_neutral_macro_f1=round(after_f1 - 0.043, 4),
            disgust_recall=d_rec,
            fear_recall=f_rec,
        )
        return {
            "postprocess": "temperature+logit_bias",
            "calibrator": "temperature",
            "adjustment": "logit_bias",
            "evaluation_mode": "cross_fitted_oof",
            "before": before,
            "after": after,
            "delta": {
                "macro_f1": round(after_f1 - raw_f1, 4),
                "excl_neutral_macro_f1": round(
                    after["excl_neutral_macro_f1"] - before["excl_neutral_macro_f1"], 4
                ),
                "disgust_recall": round(d_rec - before["disgust_recall"], 4),
                "fear_recall": round(f_rec - before["fear_recall"], 4),
                "accuracy": round(after["accuracy"] - before["accuracy"], 4),
            },
            "before_log_loss": 0.54,
            "after_log_loss": 0.47,
            "calibration_reliability": _make_calibration_reliability(ece=0.025, mce=0.065),
            "raw_calibration_reliability": _make_calibration_reliability(ece=0.072, mce=0.145),
        }

    def _head_val_entry(raw_f1: float, post_f1: float, d_rec: float, f_rec: float) -> dict[str, Any]:
        return {
            "raw_metrics": _make_metrics(
                accuracy=0.824,
                macro_f1=raw_f1,
                excl_neutral_accuracy=0.768,
                excl_neutral_macro_f1=round(raw_f1 - 0.045, 4),
                disgust_recall=round(d_rec - 0.02, 4),
                fear_recall=round(f_rec - 0.02, 4),
            ),
            "metrics": _make_metrics(
                accuracy=0.831,
                macro_f1=post_f1,
                excl_neutral_accuracy=0.776,
                excl_neutral_macro_f1=round(post_f1 - 0.042, 4),
                disgust_recall=d_rec,
                fear_recall=f_rec,
            ),
            "raw_log_loss": 0.55,
            "log_loss": 0.48,
            "calibration_reliability": _make_calibration_reliability(ece=0.031, mce=0.078),
        }

    test_clean_eval: dict[str, Any] | None = None
    if include_test_clean:
        test_clean_eval = {
            "standalone": {
                "raw": _make_metrics(
                    accuracy=0.831,
                    macro_f1=0.728,
                    excl_neutral_accuracy=0.777,
                    excl_neutral_macro_f1=0.684,
                    disgust_recall=0.47,
                    fear_recall=0.51,
                ),
                "raw_extra": {
                    "log_loss": 0.53,
                    "calibration_reliability": _make_calibration_reliability(ece=0.068, mce=0.14),
                },
                "postprocessed": _make_metrics(
                    accuracy=0.837,
                    macro_f1=0.741,
                    excl_neutral_accuracy=0.785,
                    excl_neutral_macro_f1=0.698,
                    disgust_recall=0.52,
                    fear_recall=0.54,
                ),
                "postprocessed_extra": {
                    "log_loss": 0.46,
                    "calibration_reliability": _make_calibration_reliability(ece=0.024, mce=0.06),
                },
            },
            "ensemble": {
                "raw": _make_metrics(
                    accuracy=0.842,
                    macro_f1=0.744,
                    excl_neutral_accuracy=0.791,
                    excl_neutral_macro_f1=0.702,
                    disgust_recall=0.50,
                    fear_recall=0.53,
                ),
                "raw_extra": {
                    "log_loss": 0.49,
                    "calibration_reliability": _make_calibration_reliability(ece=0.055, mce=0.12),
                },
                "postprocessed": _make_metrics(
                    accuracy=0.848,
                    macro_f1=0.758,
                    excl_neutral_accuracy=0.799,
                    excl_neutral_macro_f1=0.717,
                    disgust_recall=0.56,
                    fear_recall=0.57,
                ),
                "postprocessed_extra": {
                    "log_loss": 0.43,
                    "calibration_reliability": _make_calibration_reliability(ece=0.019, mce=0.05),
                },
            },
        }

    return {
        "metadata": {
            "seed": 42,
            "mode": "harmonized",
            "embedding_dim": 1024,
            "n_splits": 5,
            "postprocess": "temperature+logit_bias",
            "train_rows_dedup": 16374,
            "head_train_rows": 13917,
            "head_val_rows": 2457,
            "test_rows_clean": 3625,
            "test_clean_eval_passes": 1 if include_test_clean else 0,
            "class_names": list(CLASS_NAMES),
        },
        "standalone_spec": {
            "name": "shrinkage_lda_raw",
            "model_name": "shrinkage_lda",
            "preprocess": "raw",
        },
        "ensemble_base_specs": [
            {"name": "lda_raw", "model_name": "shrinkage_lda", "preprocess": "raw"},
            {"name": "rbf_svm_l2", "model_name": "rbf_svm", "preprocess": "l2"},
            {"name": "logreg_l2", "model_name": "logistic_regression", "preprocess": "l2"},
        ],
        "cv_comparison": {
            "standalone": _cv_candidate(0.7245, 0.7390, 0.50, 0.52),
            "soft_voting_ensemble": {
                **_cv_candidate(0.7380, 0.7510, 0.53, 0.55),
                "weights": [0.4, 0.35, 0.25],
            },
            "oof_stacking_ensemble": _cv_candidate(0.7420, 0.7565, 0.55, 0.56),
        },
        "head_val_comparison": {
            "standalone": _head_val_entry(0.720, 0.735, 0.49, 0.51),
            "soft_voting_ensemble": _head_val_entry(0.734, 0.748, 0.52, 0.54),
            "oof_stacking_ensemble": _head_val_entry(0.739, 0.754, 0.54, 0.56),
        },
        "selection": {
            "criterion": "cv_oof_after_macro_f1",
            "winning_standalone": "shrinkage_lda_raw",
            "winning_ensemble": "oof_stacking_ensemble",
            "winning_standalone_cv_macro_f1": 0.7390,
            "winning_ensemble_cv_macro_f1": 0.7565,
        },
        "test_clean_evaluation": test_clean_eval,
    }


class TestDLReferenceBaselinesAndLoaders(unittest.TestCase):
    def test_dl_reference_baselines_match_spec_recorded_numbers(self) -> None:
        self.assertIn("untuned_logreg_harmonized", DL_REFERENCE_BASELINES)
        self.assertIn("stage1_pytorch_mlp_head", DL_REFERENCE_BASELINES)
        self.assertIn("stage2_finetuned_convnext_rafdb", DL_REFERENCE_BASELINES)
        self.assertIn("stage2_finetuned_convnext_multidataset", DL_REFERENCE_BASELINES)

        logreg = DL_REFERENCE_BASELINES["untuned_logreg_harmonized"]
        self.assertEqual(logreg["n_samples"], 4095)
        self.assertAlmostEqual(logreg["accuracy"], 0.8222, places=4)
        self.assertAlmostEqual(logreg["macro_f1"], 0.6872, places=4)
        self.assertAlmostEqual(logreg["disgust_recall"], 0.1852, places=4)
        self.assertAlmostEqual(logreg["fear_recall"], 0.3857, places=4)
        self.assertEqual(tuple(logreg["per_class_recall"].keys()), CLASS_NAMES)

        stage1 = DL_REFERENCE_BASELINES["stage1_pytorch_mlp_head"]
        self.assertEqual(stage1["n_samples"], 3625)
        self.assertAlmostEqual(stage1["accuracy"], 0.8212, places=4)
        self.assertAlmostEqual(stage1["macro_f1"], 0.7175, places=4)
        self.assertAlmostEqual(stage1["excl_neutral_macro_f1"], 0.6737, places=4)
        self.assertAlmostEqual(stage1["disgust_recall"], 0.3935, places=4)
        self.assertAlmostEqual(stage1["fear_recall"], 0.5077, places=4)
        self.assertEqual(tuple(stage1["per_class_recall"].keys()), CLASS_NAMES)

        stage2 = DL_REFERENCE_BASELINES["stage2_finetuned_convnext_rafdb"]
        self.assertEqual(stage2["n_samples"], 3625)
        self.assertAlmostEqual(stage2["accuracy"], 0.8960, places=4)
        self.assertAlmostEqual(stage2["macro_f1"], 0.8298, places=4)
        self.assertAlmostEqual(stage2["excl_neutral_macro_f1"], 0.8015, places=4)
        self.assertAlmostEqual(stage2["disgust_recall"], 0.7097, places=4)
        self.assertAlmostEqual(stage2["fear_recall"], 0.5846, places=4)

        stage2_multi = DL_REFERENCE_BASELINES["stage2_finetuned_convnext_multidataset"]
        self.assertEqual(stage2_multi["n_samples"], 3625)
        self.assertAlmostEqual(stage2_multi["accuracy"], 0.9117, places=4)
        self.assertAlmostEqual(stage2_multi["macro_f1"], 0.8476, places=4)

    def test_loaders_accept_none_dicts_and_paths_and_validate_schemas(self) -> None:
        self.assertIsNone(load_mode_ablation(None))
        self.assertIsNone(load_pca_ablation(None))
        self.assertIsNone(load_imbalance_study(None))
        self.assertIsNone(load_train_summary(None))

        mode_data = load_mode_ablation(make_synthetic_mode_ablation())
        assert mode_data is not None
        self.assertEqual(len(mode_data["runs"]), 12)
        self.assertEqual(set(mode_data["modes"]), {"harmonized", "raw", "tightface", "degraded"})

        pca_data = load_pca_ablation(make_synthetic_pca_ablation())
        assert pca_data is not None
        self.assertEqual(len(pca_data["family_best"]), 6)
        self.assertEqual(
            set(pca_data["family_best"].keys()),
            {
                "linear",
                "kernel",
                "discriminant",
                "instance_based",
                "bagging_ensemble",
                "boosting_ensemble",
            },
        )

        imb_data = load_imbalance_study(make_synthetic_imbalance_study())
        assert imb_data is not None
        self.assertNotIn("category_pure_best", imb_data)
        self.assertEqual(imb_data["best_by_macro_f1"]["run_id"], "unweighted__adasyn__logit_bias")
        self.assertEqual(
            set(imb_data["category_best"].keys()),
            {
                "baseline",
                "weighting",
                "oversampling",
                "undersampling_hybrid",
                "oof_postprocessing",
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "train_summary.json"
            summary_path.write_text(
                json.dumps(make_synthetic_train_summary()), encoding="utf-8"
            )
            loaded_train = load_train_summary(summary_path)
            assert loaded_train is not None
            self.assertEqual(loaded_train["selection"]["winning_ensemble"], "oof_stacking_ensemble")
            self.assertIsNotNone(loaded_train["test_clean_evaluation"])

        with self.assertRaises(ValueError):
            load_mode_ablation({"runs": []})
        with self.assertRaises(ValueError):
            load_pca_ablation({"metadata": {}})
        with self.assertRaises(ValueError):
            load_imbalance_study({"runs": [{"run_id": "bad"}]})
        with self.assertRaises(ValueError):
            load_train_summary({"metadata": {}})
        with self.assertRaises(FileNotFoundError):
            load_train_summary(Path("/nonexistent/path/train_summary.json"))

    def test_validate_metric_block_handles_none_and_rejects_invalid_recall_types(self) -> None:
        # disgust_recall=None and fear_recall=None fall back to per_class_recall values
        mode_payload = make_synthetic_mode_ablation()
        first_cv = mode_payload["runs"][0]["cv_oof"]
        expected_d = first_cv["per_class_recall"]["disgust"]
        expected_f = first_cv["per_class_recall"]["fear"]
        first_cv["disgust_recall"] = None
        first_cv["fear_recall"] = None

        loaded = load_mode_ablation(mode_payload)
        assert loaded is not None
        self.assertAlmostEqual(loaded["runs"][0]["cv_oof"]["disgust_recall"], expected_d)
        self.assertAlmostEqual(loaded["runs"][0]["cv_oof"]["fear_recall"], expected_f)

        # Non-numeric or boolean recall values raise ValueError (not TypeError)
        for field in ("disgust_recall", "fear_recall"):
            for bad_val in ("not_a_number", True, False, [0.5]):
                bad_payload = make_synthetic_mode_ablation()
                bad_payload["runs"][0]["cv_oof"][field] = bad_val
                with self.assertRaises(ValueError, msg=f"field={field}, bad_val={bad_val!r}"):
                    load_mode_ablation(bad_payload)


class TestCoreDiagnosticPlots(unittest.TestCase):
    def test_headless_backend_and_core_plots_produce_valid_pngs_without_leaks(self) -> None:
        import matplotlib
        import matplotlib.pyplot as plt

        self.assertEqual(matplotlib.get_backend().lower(), "agg")

        entries = [
            {
                "label": "Shrinkage LDA (CV OOF)",
                "macro_f1": 0.7245,
                "excl_neutral_macro_f1": 0.6802,
                "accuracy": 0.8303,
                "group": "classical_ml",
            },
            {
                "label": "OOF Stacking Ensemble (test_clean)",
                "macro_f1": 0.7580,
                "excl_neutral_macro_f1": 0.7170,
                "accuracy": 0.8480,
                "group": "ensemble",
            },
            {
                "label": "Untuned LogReg (full test N=4,095)",
                "macro_f1": 0.6872,
                "excl_neutral_macro_f1": None,
                "accuracy": 0.8222,
                "group": "classical_baseline",
            },
            {
                "label": "Stage-1 PyTorch MLP (test_clean)",
                "macro_f1": 0.7175,
                "excl_neutral_macro_f1": 0.6737,
                "accuracy": 0.8212,
                "group": "dl_baseline",
            },
        ]

        cm = _make_metrics(
            accuracy=0.848,
            macro_f1=0.758,
            excl_neutral_accuracy=0.799,
            excl_neutral_macro_f1=0.717,
            disgust_recall=0.56,
            fear_recall=0.57,
        )["confusion_matrix"]

        shuffled_recalls = {
            "OOF Stacking (test_clean)": {
                cls_name: val
                for cls_name, val in reversed(
                    list(DL_REFERENCE_BASELINES["stage1_pytorch_mlp_head"]["per_class_recall"].items())
                )
            },
            "Stage-1 PyTorch MLP": DL_REFERENCE_BASELINES["stage1_pytorch_mlp_head"][
                "per_class_recall"
            ],
            "Stage-2 ConvNeXt (RAF-DB)": DL_REFERENCE_BASELINES["stage2_finetuned_convnext_rafdb"][
                "per_class_recall"
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = plot_model_comparison(entries, tmp_dir / "model_comparison.png")
            _assert_valid_png(self, p1)
            self.assertEqual(plt.get_fignums(), [])

            p2 = plot_confusion_matrix(
                cm,
                tmp_dir / "confusion_matrix.png",
                class_names=CLASS_NAMES,
                title="Ensemble Confusion Matrix (test_clean)",
            )
            _assert_valid_png(self, p2)
            self.assertEqual(plt.get_fignums(), [])

            p3 = plot_per_class_recall_heatmap(
                shuffled_recalls,
                tmp_dir / "per_class_recall_heatmap.png",
                class_names=CLASS_NAMES,
            )
            _assert_valid_png(self, p3)
            self.assertEqual(plt.get_fignums(), [])

            with self.assertRaises(ValueError):
                plot_model_comparison([], tmp_dir / "empty.png")
            with self.assertRaises(ValueError):
                plot_confusion_matrix([[1, 2], [3, 4]], tmp_dir / "bad_cm.png")
            with self.assertRaises(ValueError):
                plot_per_class_recall_heatmap(
                    {"bad_model": {"anger": 0.5}},
                    tmp_dir / "bad_recall.png",
                )


class TestStudyAndCalibrationPlots(unittest.TestCase):
    def test_imbalance_ablation_and_calibration_plots_render_valid_pngs(self) -> None:
        import matplotlib.pyplot as plt

        mode_data = load_mode_ablation(make_synthetic_mode_ablation())
        pca_data = load_pca_ablation(make_synthetic_pca_ablation())
        imb_data = load_imbalance_study(make_synthetic_imbalance_study())
        train_data = load_train_summary(make_synthetic_train_summary())
        assert mode_data is not None and pca_data is not None
        assert imb_data is not None and train_data is not None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            p_imb = plot_imbalance_comparison(
                imb_data, tmp_dir / "imbalance_comparison.png"
            )
            _assert_valid_png(self, p_imb)
            self.assertEqual(plt.get_fignums(), [])

            p_abl_both = plot_ablation_curves(
                tmp_dir / "ablation_both.png",
                mode_ablation=mode_data,
                pca_ablation=pca_data,
            )
            _assert_valid_png(self, p_abl_both)
            self.assertEqual(plt.get_fignums(), [])

            p_abl_mode = plot_ablation_curves(
                tmp_dir / "ablation_mode_only.png",
                mode_ablation=mode_data,
            )
            _assert_valid_png(self, p_abl_mode)
            self.assertEqual(plt.get_fignums(), [])

            p_abl_pca = plot_ablation_curves(
                tmp_dir / "ablation_pca_only.png",
                pca_ablation=pca_data,
            )
            _assert_valid_png(self, p_abl_pca)
            self.assertEqual(plt.get_fignums(), [])

            tc_ens = train_data["test_clean_evaluation"]["ensemble"]
            p_cal = plot_calibration_reliability(
                {
                    "Ensemble Raw (test_clean)": tc_ens["raw_extra"]["calibration_reliability"],
                    "Ensemble Post-Processed (test_clean)": tc_ens["postprocessed_extra"][
                        "calibration_reliability"
                    ],
                },
                tmp_dir / "calibration_reliability.png",
            )
            _assert_valid_png(self, p_cal)
            self.assertEqual(plt.get_fignums(), [])

            with self.assertRaises(ValueError):
                plot_imbalance_comparison({"category_best": {}}, tmp_dir / "empty_imb.png")
            with self.assertRaises(ValueError):
                plot_ablation_curves(tmp_dir / "empty_abl.png")
            with self.assertRaises(ValueError):
                plot_calibration_reliability({}, tmp_dir / "empty_cal.png")


class TestGenerateReport(unittest.TestCase):
    def test_generate_report_full_inputs_renders_tables_and_valid_relative_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "outputs" / "ml" / "benchmark_report.md"
            figures_dir = root / "outputs" / "ml" / "figures"
            summary_json = root / "outputs" / "ml" / "report_index.json"

            result = generate_report(
                output_report=report_path,
                figures_dir=figures_dir,
                mode_ablation=make_synthetic_mode_ablation(),
                pca_ablation=make_synthetic_pca_ablation(),
                imbalance_study=make_synthetic_imbalance_study(),
                train_summary=make_synthetic_train_summary(include_test_clean=True),
                summary_json=summary_json,
            )

            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_json.is_file())
            md = report_path.read_text(encoding="utf-8")

            # Verify all 6 model families, imbalance strategies, ensembles, and DL baselines appear
            for token in (
                "Executive Summary",
                "Untuned LogReg",
                "Stage-1 PyTorch MLP",
                "Stage-2 Fine-Tuned ConvNeXt",
                "0.7175",
                "0.8298",
                "0.8476",
                "0.6872",
                "linear",
                "kernel",
                "discriminant",
                "instance_based",
                "bagging_ensemble",
                "boosting_ensemble",
                "soft_voting_ensemble",
                "oof_stacking_ensemble",
                "Class Weighting",
                "Oversampling",
                "Undersampling / Hybrid",
                "OOF Post-Processing",
                "Excl-Neutral Macro-F1",
                "Disgust Recall",
                "Fear Recall",
                "head_val",
                "test_clean",
                "Calibration",
                "ECE",
            ):
                self.assertIn(token, md, f"Expected {token!r} in generated Markdown report")

            # Extract all Markdown image links and verify they are relative and exist as valid PNGs
            img_links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
            self.assertGreaterEqual(len(img_links), 6)
            for rel_link in img_links:
                self.assertFalse(Path(rel_link).is_absolute(), f"Image link must be relative: {rel_link}")
                resolved = (report_path.parent / rel_link).resolve()
                _assert_valid_png(self, resolved)

            expected_fig_keys = {
                "model_comparison",
                "confusion_matrix_standalone",
                "confusion_matrix_ensemble",
                "per_class_recall_heatmap",
                "imbalance_comparison",
                "ablation_curves",
                "calibration_reliability",
            }
            self.assertTrue(expected_fig_keys.issubset(set(result["figures"].keys())))

            index_payload = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertEqual(index_payload["inputs_present"]["train_summary"], True)
            self.assertEqual(
                set(index_payload["figures"].keys()), set(result["figures"].keys())
            )

    def test_generate_report_gracefully_handles_missing_optional_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A: train_summary omitted, only Slice 2-3 inputs present
            report_a = root / "no_train" / "benchmark_report.md"
            res_a = generate_report(
                output_report=report_a,
                figures_dir=root / "no_train" / "figures",
                mode_ablation=make_synthetic_mode_ablation(),
                pca_ablation=make_synthetic_pca_ablation(),
                imbalance_study=make_synthetic_imbalance_study(),
                train_summary=None,
            )
            self.assertTrue(report_a.is_file())
            self.assertNotIn("calibration_reliability", res_a["figures"])
            self.assertIn("model_comparison", res_a["figures"])
            self.assertIn("imbalance_comparison", res_a["figures"])
            self.assertIn("ablation_curves", res_a["figures"])

            # Case B: train_summary without test_clean_evaluation (CV fallback)
            report_b = root / "cv_only" / "benchmark_report.md"
            res_b = generate_report(
                output_report=report_b,
                figures_dir=root / "cv_only" / "figures",
                train_summary=make_synthetic_train_summary(include_test_clean=False),
            )
            self.assertTrue(report_b.is_file())
            self.assertIn("confusion_matrix_ensemble", res_b["figures"])
            self.assertIn("calibration_reliability", res_b["figures"])
            md_b = report_b.read_text(encoding="utf-8")
            self.assertIn("CV OOF", md_b)
            for rel_link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_b):
                _assert_valid_png(self, (report_b.parent / rel_link).resolve())

    def test_generate_report_renders_dynamic_split_counts_and_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A: Custom dynamic split counts (no hardcoded RAF-DB counts)
            custom_train = make_synthetic_train_summary(include_test_clean=True)
            custom_train["metadata"]["train_rows_dedup"] = 420
            custom_train["metadata"]["head_val_rows"] = 84
            custom_train["metadata"]["test_rows_clean"] = 105

            report_a = root / "dynamic" / "benchmark_report.md"
            generate_report(
                output_report=report_a,
                figures_dir=root / "dynamic" / "figures",
                train_summary=custom_train,
                dl_baselines={},
            )
            md_a = report_a.read_text(encoding="utf-8")
            self.assertIn("N=420", md_a)
            self.assertIn("N=84", md_a)
            self.assertIn("N=105", md_a)
            for hardcoded in ("16,374", "2,457", "3,625"):
                self.assertNotIn(hardcoded, md_a)

            # Case B: Omitted split counts fall back gracefully without hardcoded RAF-DB counts
            omitted_train = make_synthetic_train_summary(include_test_clean=True)
            for key in ("train_rows_dedup", "head_val_rows", "test_rows_clean"):
                omitted_train["metadata"].pop(key, None)

            report_b = root / "omitted" / "benchmark_report.md"
            generate_report(
                output_report=report_b,
                figures_dir=root / "omitted" / "figures",
                train_summary=omitted_train,
                dl_baselines={},
            )
            md_b = report_b.read_text(encoding="utf-8")
            self.assertIn("`head_val`", md_b)
            self.assertIn("`test_clean`", md_b)
            for hardcoded in ("16,374", "2,457", "3,625"):
                self.assertNotIn(hardcoded, md_b)


class TestReportCLI(unittest.TestCase):
    def test_cli_runs_end_to_end_without_pythonpath_and_writes_report_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ml_dir = root / "outputs" / "ml"
            ml_dir.mkdir(parents=True)

            (ml_dir / "benchmark_mode_ablation.json").write_text(
                json.dumps(make_synthetic_mode_ablation()), encoding="utf-8"
            )
            (ml_dir / "benchmark_6family_pca_ablation.json").write_text(
                json.dumps(make_synthetic_pca_ablation()), encoding="utf-8"
            )
            (ml_dir / "imbalance_study_harmonized.json").write_text(
                json.dumps(make_synthetic_imbalance_study()), encoding="utf-8"
            )
            (ml_dir / "train_summary.json").write_text(
                json.dumps(make_synthetic_train_summary(include_test_clean=True)),
                encoding="utf-8",
            )

            summary_json = ml_dir / "report_summary.json"
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_report.py"),
                    "--project-root",
                    str(root),
                    "--summary-json",
                    str(summary_json),
                ],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"ml_report.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            report_path = ml_dir / "benchmark_report.md"
            figures_dir = ml_dir / "figures"
            self.assertTrue(report_path.is_file())
            self.assertTrue(figures_dir.is_dir())
            self.assertTrue(summary_json.is_file())

            md = report_path.read_text(encoding="utf-8")
            img_links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
            self.assertGreaterEqual(len(img_links), 6)
            for rel_link in img_links:
                _assert_valid_png(self, (report_path.parent / rel_link).resolve())

            index_data = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertTrue(all(index_data["inputs_present"].values()))

    def test_cli_explicit_missing_input_fails_nonzero_while_missing_defaults_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ml_dir = root / "outputs" / "ml"
            ml_dir.mkdir(parents=True)
            (ml_dir / "benchmark_6family_pca_ablation.json").write_text(
                json.dumps(make_synthetic_pca_ablation()), encoding="utf-8"
            )
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

            # Only one default JSON exists -> should succeed cleanly
            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_report.py"),
                    "--project-root",
                    str(root),
                    "--output-report",
                    str(root / "custom_report.md"),
                    "--figures-dir",
                    str(root / "custom_figs"),
                ],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                ok_proc.returncode,
                0,
                f"Expected success with partial defaults:\n{ok_proc.stderr}",
            )
            self.assertTrue((root / "custom_report.md").is_file())

            # Explicitly passed missing file -> must fail cleanly
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "ml_report.py"),
                    "--project-root",
                    str(root),
                    "--train-summary",
                    str(root / "does_not_exist.json"),
                ],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
