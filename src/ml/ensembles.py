from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from .evaluation import (
    LABELS,
    _align_and_validate_probabilities,
    _stack_with_auxiliary,
    _validate_auxiliary_datasets,
    compute_metrics,
)
from .features import DIM_REDUCTION_PREPROCESS, VALID_PREPROCESS, build_feature_pipeline
from .postprocess import PostprocessPipeline, _fast_macro_f1
from .imbalance import (
    VALID_SAMPLERS,
    VALID_WEIGHTING_STRATEGIES,
    _InFoldWeightedClassifier,
    _validate_weighting_support,
    build_sampler,
    compute_class_weights,
)
from .models import ALL_MODELS, build_model, get_model_family


@dataclass(frozen=True)
class BaseModelSpec:
    """Declarative specification for a heterogeneous in-fold base learner."""

    name: str
    model_name: str
    preprocess: str = "l2"
    pca_components: int | None = None
    model_params: Mapping[str, Any] | None = None
    weighting: str = "unweighted"
    effective_beta: float = 0.999
    sampler: str = "none"
    k_neighbors: int | None = None
    mixup_alpha: float = 0.4
    jitter_std: float = 0.05
    l2_normalize_synthetic: bool | None = None
    sampler_params: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BaseModelSpec.name must be a non-empty string")
        if self.model_name not in ALL_MODELS:
            raise ValueError(
                f"Unknown model_name {self.model_name!r}; choose from {ALL_MODELS}"
            )
        if self.preprocess not in VALID_PREPROCESS:
            raise ValueError(
                f"Unknown preprocess {self.preprocess!r}; choose from {VALID_PREPROCESS}"
            )
        if self.preprocess in DIM_REDUCTION_PREPROCESS:
            if (
                self.pca_components is None
                or isinstance(self.pca_components, bool)
                or not isinstance(self.pca_components, int)
                or self.pca_components <= 0
            ):
                raise ValueError(
                    f"pca_components must be a positive integer for preprocess={self.preprocess!r}"
                )
        elif self.pca_components is not None and (
            isinstance(self.pca_components, bool)
            or not isinstance(self.pca_components, int)
            or self.pca_components <= 0
        ):
            raise ValueError("pca_components must be None or a positive integer")

        if self.weighting not in VALID_WEIGHTING_STRATEGIES:
            raise ValueError(
                f"Unknown weighting {self.weighting!r}; choose from {VALID_WEIGHTING_STRATEGIES}"
            )
        if self.weighting == "effective_number" and not (0.0 < float(self.effective_beta) < 1.0):
            raise ValueError(
                f"effective_beta must lie strictly in (0, 1); got {self.effective_beta!r}"
            )
        if self.sampler not in VALID_SAMPLERS:
            raise ValueError(
                f"Unknown sampler {self.sampler!r}; choose from {VALID_SAMPLERS}"
            )
        if self.model_params is not None:
            if not isinstance(self.model_params, Mapping):
                raise TypeError("model_params must be a mapping or None")
            object.__setattr__(self, "model_params", dict(self.model_params))
        if self.sampler_params is not None:
            if not isinstance(self.sampler_params, Mapping):
                raise TypeError("sampler_params must be a mapping or None")
            object.__setattr__(self, "sampler_params", dict(self.sampler_params))

    def _resolve_l2_normalize(self, merged_sampler_params: Mapping[str, Any]) -> bool:
        if "l2_normalize" in merged_sampler_params:
            return bool(merged_sampler_params["l2_normalize"])
        if self.l2_normalize_synthetic is not None:
            return bool(self.l2_normalize_synthetic)
        return self.preprocess == "l2"

    def build_pipeline(
        self,
        *,
        seed: int = 42,
        y_train: np.ndarray | None = None,
    ) -> ImbPipeline:
        """Build a leakage-free in-fold pipeline for this base model specification."""
        merged_sampler_params: dict[str, Any] = (
            dict(self.sampler_params) if self.sampler_params is not None else {}
        )
        feature_pipeline = build_feature_pipeline(
            self.preprocess,
            self.pca_components,
            seed=seed,
        )
        sampler = build_sampler(
            self.sampler,
            seed=seed,
            k_neighbors=merged_sampler_params.get("k_neighbors", self.k_neighbors),
            y_train=y_train,
            mixup_alpha=merged_sampler_params.get(
                "alpha", merged_sampler_params.get("mixup_alpha", self.mixup_alpha)
            ),
            jitter_std=merged_sampler_params.get(
                "noise_std", merged_sampler_params.get("jitter_std", self.jitter_std)
            ),
            l2_normalize=self._resolve_l2_normalize(merged_sampler_params),
        )
        base_estimator = build_model(
            self.model_name,
            seed=seed,
            params=self.model_params,
        )
        _validate_weighting_support(base_estimator, self.model_name, self.weighting)

        resolved_class_weights: dict[int, float] | None = None
        if self.weighting != "unweighted" and y_train is not None:
            resolved_class_weights = compute_class_weights(
                y_train,
                strategy=self.weighting,
                beta=self.effective_beta,
            )

        steps: list[tuple[str, Any]] = list(feature_pipeline.steps)
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(
            (
                "classifier",
                _InFoldWeightedClassifier(
                    estimator=base_estimator,
                    weighting=self.weighting,
                    effective_beta=self.effective_beta,
                    model_name=self.model_name,
                    class_weight_map=resolved_class_weights,
                ),
            )
        )
        return ImbPipeline(steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_name": self.model_name,
            "model_family": get_model_family(self.model_name),
            "preprocess": self.preprocess,
            "pca_components": self.pca_components,
            "model_params": dict(self.model_params) if self.model_params is not None else {},
            "weighting": self.weighting,
            "effective_beta": float(self.effective_beta),
            "sampler": self.sampler,
            "k_neighbors": self.k_neighbors,
            "mixup_alpha": float(self.mixup_alpha),
            "jitter_std": float(self.jitter_std),
            "l2_normalize_synthetic": self.l2_normalize_synthetic,
            "sampler_params": (
                dict(self.sampler_params) if self.sampler_params is not None else {}
            ),
        }


def _validate_base_specs(base_specs: Sequence[BaseModelSpec]) -> tuple[BaseModelSpec, ...]:
    if isinstance(base_specs, (str, bytes)) or not isinstance(base_specs, Sequence):
        raise TypeError("base_specs must be a non-empty sequence of BaseModelSpec")
    specs = tuple(base_specs)
    if len(specs) == 0:
        raise ValueError("base_specs must contain at least one BaseModelSpec")
    seen_names: set[str] = set()
    for spec in specs:
        if not isinstance(spec, BaseModelSpec):
            raise TypeError(
                f"Every item in base_specs must be a BaseModelSpec; got {type(spec).__name__}"
            )
        if spec.name in seen_names:
            raise ValueError(f"Duplicate base model name in base_specs: {spec.name!r}")
        seen_names.add(spec.name)
    return specs


def _normalize_weights(
    weights: Sequence[float] | np.ndarray | None,
    n_models: int,
) -> np.ndarray:
    if weights is None:
        return np.full(n_models, 1.0 / float(n_models), dtype=np.float64)
    if isinstance(weights, (str, bytes)):
        raise ValueError("weights must be a sequence of non-negative finite numbers")
    raw_list = list(weights)
    if len(raw_list) != n_models:
        raise ValueError(
            f"weights length ({len(raw_list)}) must match number of base models ({n_models})"
        )
    for item in raw_list:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError("weights must be numeric values, not booleans")
    arr = np.asarray(raw_list, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n_models:
        raise ValueError(f"weights must be a 1D sequence of length {n_models}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights must contain only finite values")
    if np.any(arr < 0.0):
        raise ValueError("weights must be non-negative")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("weights must sum to a strictly positive value")
    return arr / total


def _validate_features(x: np.ndarray, *, expected_dim: int | None = None) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0:
        raise ValueError(f"X must be a non-empty 2D array; got shape {x_arr.shape}")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X contains NaN or infinite values")
    if expected_dim is not None and x_arr.shape[1] != expected_dim:
        raise ValueError(f"Expected {expected_dim} features; got {x_arr.shape[1]}")
    return x_arr


def _validate_xy(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_arr = _validate_features(x)
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("X and y must be aligned 2D/1D arrays")
    if np.any(y_arr < 0) or np.any(y_arr >= n_classes):
        raise ValueError(f"Labels y must lie in [0, {n_classes - 1}]")
    return x_arr, y_arr


def _get_estimator_classes(estimator: Any) -> np.ndarray:
    if hasattr(estimator, "named_steps") and "classifier" in estimator.named_steps:
        return np.asarray(estimator.named_steps["classifier"].classes_)
    return np.asarray(estimator.classes_)


def _predict_aligned(
    estimator: Any,
    x: np.ndarray,
    *,
    n_classes: int,
) -> np.ndarray:
    raw_probs = estimator.predict_proba(x)
    classes = _get_estimator_classes(estimator)
    return _align_and_validate_probabilities(raw_probs, classes, n_classes=n_classes)


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Weighted probability-averaging ensemble over heterogeneous BaseModelSpecs."""

    def __init__(
        self,
        base_specs: Sequence[BaseModelSpec],
        *,
        weights: Sequence[float] | None = None,
        n_classes: int = len(LABELS),
        seed: int = 42,
    ) -> None:
        specs = _validate_base_specs(base_specs)
        _normalize_weights(weights, len(specs))
        if isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2:
            raise ValueError(f"n_classes must be an integer >= 2; got {n_classes!r}")
        self.base_specs = base_specs
        self.weights = weights
        self.n_classes = n_classes
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> SoftVotingEnsemble:
        specs = _validate_base_specs(self.base_specs)
        norm_weights = _normalize_weights(self.weights, len(specs))
        x_arr, y_arr = _validate_xy(X, y, n_classes=self.n_classes)

        fitted: list[tuple[str, ImbPipeline]] = []
        for idx, spec in enumerate(specs):
            pipeline = spec.build_pipeline(seed=self.seed + idx, y_train=y_arr)
            pipeline.fit(x_arr, y_arr)
            fitted.append((spec.name, pipeline))

        self.estimators_ = fitted
        self.weights_ = norm_weights
        self.classes_ = np.arange(self.n_classes, dtype=np.int64)
        self.n_features_in_ = int(x_arr.shape[1])
        return self

    def get_base_probabilities(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("SoftVotingEnsemble must be fit before calling predict_proba")
        x_arr = _validate_features(X, expected_dim=self.n_features_in_)
        return {
            name: _predict_aligned(est, x_arr, n_classes=self.n_classes)
            for name, est in self.estimators_
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("SoftVotingEnsemble must be fit before calling predict_proba")
        x_arr = _validate_features(X, expected_dim=self.n_features_in_)
        blended = np.zeros((x_arr.shape[0], self.n_classes), dtype=np.float64)
        for (_, est), weight in zip(self.estimators_, self.weights_):
            if weight == 0.0:
                continue
            probs = _predict_aligned(est, x_arr, n_classes=self.n_classes)
            blended += float(weight) * probs

        row_sums = blended.sum(axis=1, keepdims=True)
        if (
            not np.all(np.isfinite(blended))
            or np.any(blended < 0.0)
            or np.any(row_sums <= 0.0)
        ):
            raise RuntimeError("SoftVotingEnsemble produced invalid probability rows")
        return blended / row_sums

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)


class OOFStackingEnsemble(BaseEstimator, ClassifierMixin):
    """Out-of-fold stacking ensemble with zero target leakage into meta-features."""

    def __init__(
        self,
        base_specs: Sequence[BaseModelSpec],
        *,
        meta_estimator: BaseEstimator | None = None,
        meta_C: float = 1.0,
        n_splits: int = 5,
        n_classes: int = len(LABELS),
        seed: int = 42,
    ) -> None:
        _validate_base_specs(base_specs)
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2; got {n_splits!r}")
        if isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2:
            raise ValueError(f"n_classes must be an integer >= 2; got {n_classes!r}")
        if (
            isinstance(meta_C, bool)
            or not isinstance(meta_C, (int, float))
            or not np.isfinite(meta_C)
            or float(meta_C) <= 0.0
        ):
            raise ValueError(f"meta_C must be a positive finite number; got {meta_C!r}")
        self.base_specs = base_specs
        self.meta_estimator = meta_estimator
        self.meta_C = meta_C
        self.n_splits = n_splits
        self.n_classes = n_classes
        self.seed = seed

    def _build_meta_estimator(self) -> BaseEstimator:
        if self.meta_estimator is not None:
            return clone(self.meta_estimator)
        return build_model(
            "logistic_regression",
            seed=self.seed,
            params={"C": float(self.meta_C)},
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> OOFStackingEnsemble:
        specs = _validate_base_specs(self.base_specs)
        x_arr, y_arr = _validate_xy(X, y, n_classes=self.n_classes)
        n_samples = x_arr.shape[0]
        n_models = len(specs)

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )
        oof_meta = np.zeros((n_samples, n_models * self.n_classes), dtype=np.float64)
        fold_assignments = np.full(n_samples, -1, dtype=np.int64)
        fold_indices: list[list[int]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_arr, y_arr)):
            fold_assignments[val_idx] = fold_idx
            fold_indices.append(val_idx.tolist())
            x_tr, y_tr = x_arr[train_idx], y_arr[train_idx]
            x_va = x_arr[val_idx]

            for model_idx, spec in enumerate(specs):
                fold_pipe = spec.build_pipeline(
                    seed=self.seed + fold_idx * 100 + model_idx,
                    y_train=y_tr,
                )
                fold_pipe.fit(x_tr, y_tr)
                col_start = model_idx * self.n_classes
                oof_meta[val_idx, col_start : col_start + self.n_classes] = _predict_aligned(
                    fold_pipe, x_va, n_classes=self.n_classes
                )

        if np.any(fold_assignments < 0):
            raise RuntimeError("Internal OOF stacking failed to assign all samples to a fold")

        meta_est = self._build_meta_estimator()
        meta_est.fit(oof_meta, y_arr)

        refitted: list[tuple[str, ImbPipeline]] = []
        for model_idx, spec in enumerate(specs):
            full_pipe = spec.build_pipeline(
                seed=self.seed + 10000 + model_idx,
                y_train=y_arr,
            )
            full_pipe.fit(x_arr, y_arr)
            refitted.append((spec.name, full_pipe))

        self.oof_meta_features_ = oof_meta
        self.oof_fold_assignments_ = fold_assignments
        self.oof_fold_indices_ = fold_indices
        self.meta_estimator_ = meta_est
        self.estimators_ = refitted
        self.classes_ = np.arange(self.n_classes, dtype=np.int64)
        self.n_features_in_ = int(x_arr.shape[1])
        return self

    def _build_test_meta_features(self, x_arr: np.ndarray) -> np.ndarray:
        blocks = [
            _predict_aligned(est, x_arr, n_classes=self.n_classes)
            for _, est in self.estimators_
        ]
        return np.hstack(blocks)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "meta_estimator_") or not hasattr(self, "estimators_"):
            raise RuntimeError("OOFStackingEnsemble must be fit before calling predict_proba")
        x_arr = _validate_features(X, expected_dim=self.n_features_in_)
        meta_features = self._build_test_meta_features(x_arr)
        return _predict_aligned(self.meta_estimator_, meta_features, n_classes=self.n_classes)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)


def default_diverse_base_specs(seed: int = 42) -> tuple[BaseModelSpec, ...]:
    """Return strong, diverse classical base models informed by Slices 2 and 3 CV results.

    Spans three distinct model families (discriminant, linear margin/probabilistic,
    and gradient-boosted trees) combined with winning in-fold imbalance strategies
    (embedding mixup oversampling and Cui et al. effective-number weighting).
    """
    del seed  # Per-model seeds are deterministically derived by the enclosing ensemble
    return (
        BaseModelSpec(
            name="shrinkage_lda_raw",
            model_name="shrinkage_lda",
            preprocess="raw",
            weighting="unweighted",
            sampler="none",
        ),
        BaseModelSpec(
            name="logreg_l2_mixup",
            model_name="logistic_regression",
            preprocess="l2",
            model_params={"C": 1.0},
            weighting="unweighted",
            sampler="embedding_mixup",
        ),
        BaseModelSpec(
            name="calibrated_linear_svc_l2",
            model_name="calibrated_linear_svc",
            preprocess="l2",
            model_params={"C": 1.0, "cv": 2, "tol": 1e-3},
            weighting="unweighted",
            sampler="none",
        ),
        BaseModelSpec(
            name="xgboost_l2_effnum",
            model_name="xgboost",
            preprocess="l2",
            model_params={"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4},
            weighting="effective_number",
            effective_beta=0.999,
            sampler="none",
        ),
    )


def optimize_soft_voting_weights(
    base_oof_probs: Sequence[np.ndarray],
    y_true: np.ndarray,
    *,
    n_grid: int = 21,
    n_rounds: int = 3,
) -> np.ndarray:
    """Deterministic coordinate search for non-negative normalized soft-voting weights.

    Strictly fits on OOF base probabilities and training labels, maximizing Macro-F1
    with negative multi-class log-loss as a calibration tie-breaker.
    """
    if len(base_oof_probs) == 0:
        raise ValueError("base_oof_probs must contain at least one probability matrix")
    probs_list = [np.asarray(p, dtype=np.float64) for p in base_oof_probs]
    first_shape = probs_list[0].shape
    if len(first_shape) != 2 or first_shape[0] == 0 or first_shape[1] < 2:
        raise ValueError(f"Expected 2D probability matrices (N, C>=2); got {first_shape}")
    for p in probs_list:
        if p.shape != first_shape or not np.all(np.isfinite(p)) or np.any(p < 0.0):
            raise ValueError("All base_oof_probs must have matching shape and finite non-negative values")

    n_samples, n_classes = first_shape
    y_arr = np.asarray(y_true, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
        raise ValueError("y_true length must match base_oof_probs row count")

    n_models = len(probs_list)
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)

    stacked = np.stack(probs_list, axis=0)  # (M, N, C)
    labels_list = list(range(n_classes))

    def _score(weights: np.ndarray) -> tuple[float, float]:
        norm_w = weights / float(weights.sum())
        blended = np.tensordot(norm_w, stacked, axes=([0], [0]))
        blended = np.clip(blended, 1e-12, 1.0)
        blended /= blended.sum(axis=1, keepdims=True)
        preds = np.argmax(blended, axis=1)
        f1 = _fast_macro_f1(y_arr, preds, n_classes)
        nll = float(log_loss(y_arr, blended, labels=labels_list))
        return f1, -nll

    def _is_better(cand: tuple[float, float], best: tuple[float, float]) -> bool:
        if cand[0] > best[0] + 1e-9:
            return True
        if abs(cand[0] - best[0]) <= 1e-9 and cand[1] > best[1] + 1e-9:
            return True
        return False

    weights = np.full(n_models, 1.0 / float(n_models), dtype=np.float64)
    best_score = _score(weights)
    grid = np.linspace(0.0, 1.0, max(3, int(n_grid)))

    for _ in range(max(1, int(n_rounds))):
        improved = False
        for m_idx in range(n_models):
            best_w_val = float(weights[m_idx])
            for cand_val in grid:
                cand_w = weights.copy()
                cand_w[m_idx] = float(cand_val)
                if float(cand_w.sum()) <= 0.0:
                    continue
                cand_score = _score(cand_w)
                if _is_better(cand_score, best_score):
                    best_score = cand_score
                    best_w_val = float(cand_val)
                    improved = True
            weights[m_idx] = best_w_val
        weights = weights / float(weights.sum())
        if not improved:
            break

    return weights / float(weights.sum())


def _instantiate_fold_estimator(
    estimator: BaseEstimator | BaseModelSpec,
    *,
    fold_seed: int,
    y_train: np.ndarray,
) -> Any:
    if isinstance(estimator, BaseModelSpec):
        return estimator.build_pipeline(seed=fold_seed, y_train=y_train)
    cloned = clone(estimator)
    if hasattr(cloned, "set_params") and "seed" in cloned.get_params(deep=False):
        cloned.set_params(seed=fold_seed)
    return cloned


def run_ensemble_cv(
    x: np.ndarray,
    y: np.ndarray,
    estimator: BaseEstimator | BaseModelSpec,
    *,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    n_splits: int = 5,
    seed: int = 42,
    n_classes: int = len(LABELS),
) -> dict[str, Any]:
    """Run leak-free Stratified CV for an ensemble or BaseModelSpec."""
    x_arr, y_arr = _validate_xy(x, y, n_classes=n_classes)
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError(f"n_splits must be an integer >= 2; got {n_splits!r}")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_arr.shape[1])

    probabilities = np.zeros((x_arr.shape[0], n_classes), dtype=np.float64)
    fold_indices: list[list[int]] = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_arr, y_arr)):
        fit_x, fit_y = _stack_with_auxiliary(
            x_arr[train_idx], y_arr[train_idx], validated_aux
        )
        fold_est = _instantiate_fold_estimator(
            estimator, fold_seed=seed + fold_idx, y_train=fit_y
        )
        fold_est.fit(fit_x, fit_y)
        probabilities[val_idx] = _predict_aligned(
            fold_est, x_arr[val_idx], n_classes=n_classes
        )
        fold_indices.append(val_idx.tolist())

    predictions = np.argmax(probabilities, axis=1).astype(np.int64)
    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "metrics": compute_metrics(y_arr, predictions),
        "fold_indices": fold_indices,
    }


fit_predict_oof = run_ensemble_cv


def evaluate_ensemble_head_validation(
    x_full: np.ndarray,
    y_full: np.ndarray,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    estimator: BaseEstimator | BaseModelSpec,
    *,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    postprocess_method: str = "none",
    postprocess_n_splits: int = 5,
    seed: int = 42,
    n_classes: int = len(LABELS),
) -> dict[str, Any]:
    """Fit estimator and optional OOF post-processing strictly on head_train, score head_val."""
    x_arr, y_arr = _validate_xy(x_full, y_full, n_classes=n_classes)
    train_idx = list(train_indices)
    val_idx = list(val_indices)
    if len(set(train_idx)) != len(train_idx):
        raise ValueError("Head train indices contain duplicates")
    if len(set(val_idx)) != len(val_idx):
        raise ValueError("Head validation indices contain duplicates")
    if set(train_idx).intersection(val_idx):
        raise ValueError("Head train and validation indices overlap")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_arr.shape[1])

    x_head_train = x_arr[np.asarray(train_idx, dtype=np.int64)]
    y_head_train = y_arr[np.asarray(train_idx, dtype=np.int64)]
    x_head_val = x_arr[np.asarray(val_idx, dtype=np.int64)]
    y_head_val = y_arr[np.asarray(val_idx, dtype=np.int64)]

    fit_x, fit_y = _stack_with_auxiliary(x_head_train, y_head_train, validated_aux)
    fitted_est = _instantiate_fold_estimator(estimator, fold_seed=seed, y_train=fit_y)
    fitted_est.fit(fit_x, fit_y)

    raw_probs = _predict_aligned(fitted_est, x_head_val, n_classes=n_classes)
    raw_preds = np.argmax(raw_probs, axis=1).astype(np.int64)
    raw_metrics = compute_metrics(y_head_val, raw_preds)

    if postprocess_method == "none":
        post_pipeline = PostprocessPipeline(method="none")
        final_probs = raw_probs
        final_preds = raw_preds
        final_metrics = raw_metrics
    else:
        head_cv = run_ensemble_cv(
            x_head_train,
            y_head_train,
            estimator,
            auxiliary_datasets=validated_aux,
            n_splits=postprocess_n_splits,
            seed=seed,
            n_classes=n_classes,
        )
        post_pipeline = PostprocessPipeline(method=postprocess_method).fit(
            head_cv["probabilities"], y_head_train
        )
        final_probs = post_pipeline.transform_proba(raw_probs)
        final_preds = post_pipeline.predict(raw_probs)
        final_metrics = compute_metrics(y_head_val, final_preds)

    return {
        "raw_probabilities": raw_probs,
        "raw_predictions": raw_preds,
        "raw_metrics": raw_metrics,
        "probabilities": final_probs,
        "predictions": final_preds,
        "metrics": final_metrics,
        "postprocess_params": post_pipeline.to_dict(),
    }
