import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.models import (
    MODEL_FAMILIES,
    VALID_MODELS,
    build_baseline_model,
    build_model,
    get_model_family,
    get_sweep_grid,
    list_models,
)


EXPECTED_MODELS = {
    "logistic_regression",
    "calibrated_linear_svc",
    "rbf_svm",
    "shrinkage_lda",
    "cosine_knn",
    "extra_trees",
    "random_forest",
    "lightgbm",
    "xgboost",
}


def _make_separable_7class_data(
    samples_per_class: int = 8,
    dim: int = 12,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.5, size=(7, dim)).astype(np.float32)
    x_train_parts = []
    y_train_parts = []
    x_val_parts = []
    for class_id in range(7):
        x_train_parts.append(
            centers[class_id] + rng.normal(scale=0.6, size=(samples_per_class, dim)).astype(np.float32)
        )
        y_train_parts.append(np.full(samples_per_class, class_id, dtype=np.int64))
        x_val_parts.append(
            centers[class_id] + rng.normal(scale=0.6, size=(2, dim)).astype(np.float32)
        )
    return (
        np.vstack(x_train_parts),
        np.concatenate(y_train_parts),
        np.vstack(x_val_parts),
    )


def _fast_params(model_name: str) -> dict[str, object]:
    if model_name in ("extra_trees", "random_forest", "lightgbm", "xgboost"):
        return {"n_estimators": 20}
    if model_name == "cosine_knn":
        return {"n_neighbors": 5}
    return {}


class TestModelRegistry(unittest.TestCase):
    def test_registry_covers_all_six_families_and_nine_models(self) -> None:
        self.assertEqual(len(MODEL_FAMILIES), 6)
        all_models = list_models()
        self.assertEqual(set(all_models), EXPECTED_MODELS)
        self.assertEqual(len(all_models), 9)

        flattened = [name for names in MODEL_FAMILIES.values() for name in names]
        self.assertEqual(set(flattened), EXPECTED_MODELS)
        self.assertEqual(len(flattened), 9)

        for family, names in MODEL_FAMILIES.items():
            self.assertEqual(list_models(family=family), tuple(names))
            for name in names:
                self.assertEqual(get_model_family(name), family)

    def test_baseline_models_backwards_compatibility(self) -> None:
        self.assertEqual(VALID_MODELS, ("logistic_regression", "shrinkage_lda"))
        x_train, y_train, x_val = _make_separable_7class_data()
        for name in VALID_MODELS:
            est = build_baseline_model(name, seed=42)
            est.fit(x_train, y_train)
            probs = est.predict_proba(x_val)
            self.assertEqual(probs.shape, (x_val.shape[0], 7))
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

        with self.assertRaisesRegex(ValueError, "Unknown baseline model"):
            build_baseline_model("xgboost")

    def test_every_model_satisfies_probability_contract_and_determinism(self) -> None:
        x_train, y_train, x_val = _make_separable_7class_data(samples_per_class=6, dim=10, seed=5)

        for model_name in list_models():
            params = _fast_params(model_name)
            first = build_model(model_name, seed=42, params=params)
            second = build_model(model_name, seed=42, params=params)

            first.fit(x_train, y_train)
            second.fit(x_train, y_train)
            probs_first = first.predict_proba(x_val)
            probs_second = second.predict_proba(x_val)

            self.assertEqual(probs_first.shape, (x_val.shape[0], 7), msg=model_name)
            self.assertTrue(np.all(np.isfinite(probs_first)), msg=f"{model_name} produced non-finite probs")
            self.assertTrue(np.all(probs_first >= 0.0), msg=f"{model_name} produced negative probs")
            np.testing.assert_allclose(probs_first.sum(axis=1), 1.0, atol=1e-5, err_msg=model_name)
            np.testing.assert_allclose(probs_first, probs_second, atol=1e-6, err_msg=f"{model_name} not deterministic")

    def test_calibrated_models_handle_small_synthetic_folds(self) -> None:
        # Only 2 samples per class, smaller than the default calibration cv=3
        x_train, y_train, x_val = _make_separable_7class_data(samples_per_class=2, dim=6, seed=13)
        for model_name in ("calibrated_linear_svc", "rbf_svm"):
            est = build_model(model_name, seed=42)
            est.fit(x_train, y_train)
            probs = est.predict_proba(x_val)
            self.assertEqual(probs.shape, (x_val.shape[0], 7), msg=model_name)
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all(probs >= 0.0))
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_hyperparameter_overrides_change_model_behavior(self) -> None:
        x_train, y_train, x_val = _make_separable_7class_data(samples_per_class=6, dim=10, seed=21)
        weak_reg = build_model("logistic_regression", seed=42, params={"C": 100.0})
        strong_reg = build_model("logistic_regression", seed=42, params={"C": 0.01})
        weak_reg.fit(x_train, y_train)
        strong_reg.fit(x_train, y_train)
        self.assertFalse(
            np.allclose(weak_reg.predict_proba(x_val), strong_reg.predict_proba(x_val), atol=1e-3)
        )

    def test_sweep_grids_are_valid_and_buildable(self) -> None:
        for model_name in list_models():
            grid = get_sweep_grid(model_name)
            self.assertGreaterEqual(len(grid), 2, msg=f"{model_name} should define >= 2 sweep configs")
            for cfg in grid:
                self.assertIsInstance(cfg, dict)
                est = build_model(model_name, seed=42, params=cfg)
                self.assertTrue(hasattr(est, "predict_proba"))

            # Mutating returned grid dicts must not pollute future calls
            grid[0]["__mutated__"] = True
            fresh_grid = get_sweep_grid(model_name)
            self.assertNotIn("__mutated__", fresh_grid[0])

    def test_unknown_model_family_and_invalid_params_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            build_model("nonexistent_model")
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            get_model_family("nonexistent_model")
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            get_sweep_grid("nonexistent_model")
        with self.assertRaisesRegex(ValueError, "Unknown model family"):
            list_models(family="deep_learning")
        with self.assertRaises((TypeError, ValueError)):
            build_model("logistic_regression", params={"not_a_real_param": 123})


if __name__ == "__main__":
    unittest.main()
