import numpy as np

from src.ml.evaluation import compute_metrics, run_stratified_cv


def test_metrics_include_required_sections():
    y_true = np.array([0, 0, 1, 2, 4, 4, 5, 6])
    y_pred = np.array([0, 1, 1, 2, 4, 5, 5, 6])

    metrics = compute_metrics(y_true, y_pred)

    assert set(metrics["per_class_recall"]) == {
        "anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"
    }
    assert "excl_neutral_accuracy" in metrics
    assert "excl_neutral_macro_f1" in metrics
    assert "disgust_recall" in metrics
    assert "fear_recall" in metrics
    assert len(metrics["confusion_matrix"]) == 7
    assert all(len(row) == 7 for row in metrics["confusion_matrix"])


def test_synthetic_oof_probabilities_are_normalized_and_deterministic():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(35, 8)).astype(np.float32)
    y = np.repeat(np.arange(7), 5)

    first = run_stratified_cv(x, y, "logistic_regression", "l2", seed=42)
    second = run_stratified_cv(x, y, "logistic_regression", "l2", seed=42)

    probabilities = first["probabilities"]
    assert probabilities.shape == (35, 7)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(probabilities, second["probabilities"])
