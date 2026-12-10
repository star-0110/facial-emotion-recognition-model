import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.features import build_feature_pipeline


class TestFeaturePipelines(unittest.TestCase):
    def test_l2_pipeline_normalizes_rows(self) -> None:
        pipeline = build_feature_pipeline("l2")
        x = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
        transformed = pipeline.fit_transform(x)
        np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1.0, atol=1e-6)

    def test_l2_std_pipeline_fits_scaler_on_training_fold_only(self) -> None:
        train = np.array(
            [[1.0, 0.0], [0.0, 1.0], [3.0, 4.0], [4.0, 3.0]],
            dtype=np.float32,
        )
        validation = np.array([[10.0, -10.0], [-1.0, 2.0]], dtype=np.float32)

        pipeline = build_feature_pipeline("l2_std")
        train_scaled = pipeline.fit_transform(train)
        val_scaled = pipeline.transform(validation)

        # Manual train-only L2 + StandardScaler expectation
        train_l2 = train / np.linalg.norm(train, axis=1, keepdims=True)
        val_l2 = validation / np.linalg.norm(validation, axis=1, keepdims=True)
        expected_val = (val_l2 - train_l2.mean(axis=0)) / train_l2.std(axis=0)

        np.testing.assert_allclose(train_scaled.mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(val_scaled, expected_val, atol=1e-5)

        # Verify a leaky scaler fit on train+validation produces a materially different result
        leaky_pipeline = build_feature_pipeline("l2_std")
        leaky_pipeline.fit(np.vstack([train, validation]))
        leaky_val_scaled = leaky_pipeline.transform(validation)
        self.assertFalse(np.allclose(val_scaled, leaky_val_scaled, atol=1e-2))

    def test_l2_pca_pipeline_fits_strictly_on_training_fold_and_reduces_dim(self) -> None:
        rng = np.random.default_rng(123)
        train = rng.normal(size=(20, 6)).astype(np.float32)
        validation = rng.normal(loc=5.0, scale=2.0, size=(5, 6)).astype(np.float32)

        pipeline = build_feature_pipeline("l2_pca", pca_components=3)
        train_proj = pipeline.fit_transform(train)
        val_proj = pipeline.transform(validation)

        self.assertEqual(train_proj.shape, (20, 3))
        self.assertEqual(val_proj.shape, (5, 3))

        # Fit PCA on train+validation and verify fitted PCA components differ from train-only fit
        leaky_pipeline = build_feature_pipeline("l2_pca", pca_components=3)
        leaky_pipeline.fit(np.vstack([train, validation]))
        self.assertFalse(
            np.allclose(
                np.abs(pipeline.named_steps["pca"].components_),
                np.abs(leaky_pipeline.named_steps["pca"].components_),
                atol=1e-3,
            )
        )

    def test_l2_pca_requires_positive_pca_components(self) -> None:
        for bad in (None, 0, -2):
            with self.assertRaisesRegex(ValueError, "pca_components"):
                build_feature_pipeline("l2_pca", pca_components=bad)

    def test_unknown_preprocess_mode_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown preprocess mode"):
            build_feature_pipeline("unknown")


if __name__ == "__main__":
    unittest.main()
