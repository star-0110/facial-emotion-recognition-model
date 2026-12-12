from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .data import CLASS_NAMES
from .features import build_feature_pipeline
from .models import VALID_MODELS, build_baseline_model, build_model


LABELS = tuple(range(len(CLASS_NAMES)))
NEUTRAL_ID = CLASS_NAMES.index("neutral")
NON_NEUTRAL_IDS = tuple(i for i in LABELS if i != NEUTRAL_ID)


@dataclass(frozen=True)
class EvalConfig:
    model_name: str
    preprocess: str = "l2"
    seed: int = 42
    pca_components: int | None = None
    model_params: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.model_params is not None:
            if not isinstance(self.model_params, Mapping):
                raise TypeError("model_params must be a mapping or None")
            object.__setattr__(
                self, "model_params", MappingProxyType(dict(self.model_params))
            )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    recalls = recall_score(
        y_true,
        y_pred,
        labels=list(LABELS),
        average=None,
        zero_division=0,
    )
    per_class_recall = {
        name: float(recalls[index])
        for index, name in enumerate(CLASS_NAMES)
    }
    non_neutral_mask = y_true != NEUTRAL_ID
    if np.any(non_neutral_mask):
        excl_neutral_accuracy = float(
            accuracy_score(y_true[non_neutral_mask], y_pred[non_neutral_mask])
        )
        excl_neutral_macro_f1 = float(
            f1_score(
                y_true[non_neutral_mask],
                y_pred[non_neutral_mask],
                labels=list(NON_NEUTRAL_IDS),
                average="macro",
                zero_division=0,
            )
        )
    else:
        excl_neutral_accuracy = 0.0
        excl_neutral_macro_f1 = 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
        ),
        "excl_neutral_accuracy": excl_neutral_accuracy,
        "excl_neutral_macro_f1": excl_neutral_macro_f1,
        "per_class_recall": per_class_recall,
        "disgust_recall": per_class_recall["disgust"],
        "fear_recall": per_class_recall["fear"],
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(LABELS)
        ).tolist(),
    }


def compute_calibration_reliability(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute binned top-class calibration reliability stats (ECE, MCE, and bin summaries)."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer; got {n_bins!r}")
    y_arr = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError(f"probabilities must be a non-empty 2D array; got {probs.shape}")
    if y_arr.ndim != 1 or y_arr.shape[0] != probs.shape[0]:
        raise ValueError("y_true and probabilities must have the same number of rows")
    if np.any(y_arr < 0) or np.any(y_arr >= probs.shape[1]):
        raise ValueError(f"y_true labels must lie in [0, {probs.shape[1] - 1}]")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0):
        raise ValueError("probabilities must contain finite non-negative values")

    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("probabilities contain a zero-sum row")
    norm_probs = probs / row_sums

    confidences = np.max(norm_probs, axis=1)
    predictions = np.argmax(norm_probs, axis=1)
    accuracies = (predictions == y_arr).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts: list[int] = []
    bin_confidences: list[float | None] = []
    bin_accuracies: list[float | None] = []
    ece = 0.0
    mce = 0.0
    n_total = float(y_arr.shape[0])

    for b in range(n_bins):
        low = float(edges[b])
        high = float(edges[b + 1])
        if b == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        bin_counts.append(count)
        if count == 0:
            bin_confidences.append(None)
            bin_accuracies.append(None)
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        bin_confidences.append(avg_conf)
        bin_accuracies.append(avg_acc)

    return {
        "n_bins": int(n_bins),
        "ece": float(ece),
        "mce": float(mce),
        "bin_edges": [float(e) for e in edges],
        "bin_counts": bin_counts,
        "bin_confidences": bin_confidences,
        "bin_accuracies": bin_accuracies,
    }


def _make_pipeline(config: EvalConfig) -> Pipeline:
    feature_pipeline = build_feature_pipeline(
        config.preprocess,
        config.pca_components,
        seed=config.seed,
    )
    if config.model_name in VALID_MODELS and not config.model_params:
        classifier = build_baseline_model(config.model_name, config.seed)
    else:
        classifier = build_model(
            config.model_name,
            seed=config.seed,
            params=config.model_params,
        )
    return Pipeline(
        [
            ("features", feature_pipeline),
            ("classifier", classifier),
        ]
    )


def _validate_auxiliary_datasets(
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]],
    expected_dim: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    validated: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, pair in enumerate(auxiliary_datasets):
        if len(pair) != 2:
            raise ValueError(f"Auxiliary dataset #{idx} must be an (embeddings, labels) pair")
        aux_x = np.asarray(pair[0], dtype=np.float32)
        aux_y = np.asarray(pair[1], dtype=np.int64)
        if aux_x.ndim != 2 or aux_y.ndim != 1 or aux_x.shape[0] != aux_y.shape[0]:
            raise ValueError(
                f"Auxiliary dataset #{idx} embeddings and labels must be aligned 2D/1D arrays"
            )
        if aux_x.shape[1] != expected_dim:
            raise ValueError(
                f"Auxiliary dataset #{idx} feature dimension {aux_x.shape[1]} != {expected_dim}"
            )
        validated.append((aux_x, aux_y))
    return validated


def _stack_with_auxiliary(
    x_train: np.ndarray,
    y_train: np.ndarray,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if not auxiliary_datasets:
        return x_train, y_train
    fit_x = np.vstack([x_train] + [aux_x for aux_x, _ in auxiliary_datasets])
    fit_y = np.concatenate([y_train] + [aux_y for _, aux_y in auxiliary_datasets])
    return fit_x, fit_y


def _get_estimator_classes(
    estimator: Any,
    *,
    error_cls: type[Exception] = ValueError,
) -> np.ndarray:
    if hasattr(estimator, "named_steps") and "classifier" in estimator.named_steps:
        clf = estimator.named_steps["classifier"]
        if hasattr(clf, "classes_"):
            return np.asarray(clf.classes_)
    if hasattr(estimator, "classes_"):
        return np.asarray(estimator.classes_)
    raise error_cls(
        f"Loaded estimator {type(estimator).__name__} does not expose classes_"
    )


def _align_and_validate_probabilities(
    raw_probs: np.ndarray,
    classes: Sequence[int] | np.ndarray,
    n_classes: int = len(LABELS),
) -> np.ndarray:
    aligned = np.zeros((raw_probs.shape[0], n_classes), dtype=np.float64)
    for local_index, class_id in enumerate(classes):
        aligned[:, int(class_id)] = raw_probs[:, local_index]

    row_sums = aligned.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(aligned)) or np.any(aligned < 0.0) or np.any(row_sums <= 0.0):
        raise RuntimeError("Model produced an invalid probability row")
    aligned /= row_sums
    return aligned


def _fit_predict_aligned(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    config: EvalConfig,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
) -> np.ndarray:
    pipeline = _make_pipeline(config)
    fit_x, fit_y = _stack_with_auxiliary(x_train, y_train, auxiliary_datasets)
    pipeline.fit(fit_x, fit_y)
    raw_probs = pipeline.predict_proba(x_val)
    classes = pipeline.named_steps["classifier"].classes_
    return _align_and_validate_probabilities(raw_probs, classes)


def run_stratified_cv(
    x: np.ndarray,
    y: np.ndarray,
    config: EvalConfig,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    n_splits: int = 5,
) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("CV embeddings and labels must be aligned 2D/1D arrays")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x.shape[1])

    probabilities = np.zeros((x.shape[0], len(LABELS)), dtype=np.float64)
    oof_indices: list[np.ndarray] = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.seed)

    for train_indices, val_indices in skf.split(x, y):
        probabilities[val_indices] = _fit_predict_aligned(
            x[train_indices],
            y[train_indices],
            x[val_indices],
            config=config,
            auxiliary_datasets=validated_aux,
        )
        oof_indices.append(val_indices)

    y_pred = np.argmax(probabilities, axis=1).astype(np.int64)
    return {
        "probabilities": probabilities,
        "predictions": y_pred,
        "metrics": compute_metrics(y, y_pred),
        "fold_indices": [indices.tolist() for indices in oof_indices],
    }


def evaluate_head_validation(
    x_full: np.ndarray,
    y_full: np.ndarray,
    train_indices: list[int],
    val_indices: list[int],
    config: EvalConfig,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
) -> dict[str, Any]:
    x_full = np.asarray(x_full, dtype=np.float32)
    y_full = np.asarray(y_full, dtype=np.int64)
    if x_full.ndim != 2 or y_full.ndim != 1 or x_full.shape[0] != y_full.shape[0]:
        raise ValueError("Head embeddings and labels must be aligned 2D/1D arrays")
    if len(set(train_indices)) != len(train_indices):
        raise ValueError("Head train indices contain duplicates")
    if len(set(val_indices)) != len(val_indices):
        raise ValueError("Head validation indices contain duplicates")
    if set(train_indices).intersection(val_indices):
        raise ValueError("Head train and validation indices overlap")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_full.shape[1])

    aligned = _fit_predict_aligned(
        x_full[np.asarray(train_indices)],
        y_full[np.asarray(train_indices)],
        x_full[np.asarray(val_indices)],
        config=config,
        auxiliary_datasets=validated_aux,
    )
    predictions = np.argmax(aligned, axis=1).astype(np.int64)
    return {
        "probabilities": aligned,
        "predictions": predictions,
        "metrics": compute_metrics(
            y_full[np.asarray(val_indices)],
            predictions,
        ),
    }
