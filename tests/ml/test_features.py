import numpy as np

from src.ml.features import build_feature_pipeline


def test_l2_pipeline_normalizes_rows():
    pipeline = build_feature_pipeline("l2")
    x = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    transformed = pipeline.fit_transform(x)
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1.0)


def test_l2_std_pipeline_fits_scaler_on_training_fold_only():
    pipeline = build_feature_pipeline("l2_std")
    train = np.array([[3.0, 4.0], [6.0, 8.0]], dtype=np.float32)
    validation = np.array([[30.0, 40.0]], dtype=np.float32)
    pipeline.fit(train)

    train_scaled = pipeline.transform(train)
    validation_scaled = pipeline.transform(validation)

    np.testing.assert_allclose(train_scaled.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(validation_scaled, [[0.0, 0.0]], atol=1e-6)
