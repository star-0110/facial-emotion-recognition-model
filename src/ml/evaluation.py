from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .features import build_feature_pipeline
from .models import build_baseline_model


CLASS_NAMES = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
LABELS = tuple(range(7))
NON_NEUTRAL_IDS = tuple(i for i in LABELS if i != 4)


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
    neutral_id = 4
    non_neutral_mask = y_true != neutral_id
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
        ),
        "excl_neutral_accuracy": float(
            accuracy_score(y_true[non_neutral_mask], y_pred[non_neutral_mask])
        ),
        "excl_neutral_macro_f1": float(
            f1_score(
                y_true[non_neutral_mask],
                y_pred[non_neutral_mask],
                labels=list(NON_NEUTRAL_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_recall": per_class_recall,
        "disgust_recall": per_class_recall["disgust"],
        "fear_recall": per_class_recall["fear"],
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(LABELS)
        ).tolist(),
    }


def _make_pipeline(model_name: str, preprocess: str, seed: int, pca_components: int | None) -> Pipeline:
    feature_pipeline = build_feature_pipeline(preprocess, pca_components)
    classifier = build_baseline_model(model_name, seed)
    return Pipeline(
        [
            ("features", feature_pipeline),
            ("classifier", classifier),
        ]
    )


def run_stratified_cv(
    x: np.ndarray,
    y: np.ndarray,
    model_name: str,
    preprocess: str = "l2",
    seed: int = 42,
    pca_components: int | None = None,
    auxiliary_embeddings: list[np.ndarray] | None = None,
    auxiliary_labels: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("CV embeddings and labels must be aligned 2D/1D arrays")

    probabilities = np.zeros((x.shape[0], len(LABELS)), dtype=np.float64)
    oof_indices: list[np.ndarray] = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for fold_number, (train_indices, val_indices) in enumerate(skf.split(x, y)):
        if set(train_indices).intersection(val_indices):
            raise ValueError("CV train and validation folds overlap")
        pipeline = _make_pipeline(model_name, preprocess, seed, pca_components)
        fold_x = x[train_indices]
        fold_y = y[train_indices]
        if auxiliary_embeddings:
            fold_x = np.vstack(
                [fold_x] + [np.asarray(item, dtype=np.float32) for item in auxiliary_embeddings]
            )
            fold_y = np.concatenate(
                [fold_y] + [np.asarray(item, dtype=np.int64) for item in (auxiliary_labels or [])]
            )
        pipeline.fit(fold_x, fold_y)
        fold_probabilities = pipeline.predict_proba(x[val_indices])
        fold_classes = pipeline.named_steps["classifier"].classes_
        for local_index, class_id in enumerate(fold_classes):
            probabilities[val_indices, int(class_id)] = fold_probabilities[:, local_index]
        oof_indices.append(val_indices)

    if any(probabilities.sum(axis=1) <= 0):
        raise RuntimeError("CV produced an invalid OOF probability row")
    probabilities /= probabilities.sum(axis=1, keepdims=True)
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
    model_name: str,
    preprocess: str = "l2",
    seed: int = 42,
    pca_components: int | None = None,
    auxiliary_embeddings: list[np.ndarray] | None = None,
    auxiliary_labels: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    x_full = np.asarray(x_full, dtype=np.float32)
    y_full = np.asarray(y_full, dtype=np.int64)
    train_set = set(train_indices)
    val_set = set(val_indices)
    if train_set.intersection(val_set):
        raise ValueError("Head train and validation indices overlap")

    pipeline = _make_pipeline(model_name, preprocess, seed, pca_components)
    head_x = x_full[np.asarray(train_indices)]
    head_y = y_full[np.asarray(train_indices)]
    if auxiliary_embeddings:
        head_x = np.vstack(
            [head_x] + [np.asarray(item, dtype=np.float32) for item in auxiliary_embeddings]
        )
        head_y = np.concatenate(
            [head_y] + [np.asarray(item, dtype=np.int64) for item in (auxiliary_labels or [])]
        )
    pipeline.fit(head_x, head_y)
    probabilities = pipeline.predict_proba(x_full[np.asarray(val_indices)])
    classes = pipeline.named_steps["classifier"].classes_
    aligned = np.zeros((len(val_indices), len(LABELS)), dtype=np.float64)
    for local_index, class_id in enumerate(classes):
        aligned[:, int(class_id)] = probabilities[:, local_index]
    aligned /= aligned.sum(axis=1, keepdims=True)
    predictions = np.argmax(aligned, axis=1).astype(np.int64)

    return {
        "probabilities": aligned,
        "predictions": predictions,
        "metrics": compute_metrics(
            y_full[np.asarray(val_indices)],
            predictions,
        ),
    }
