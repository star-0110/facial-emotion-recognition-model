from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC


VALID_MODELS = ("logistic_regression", "shrinkage_lda")

_CALIBRATION_KEYS = frozenset({"cv", "method", "ensemble"})
_LOGREG_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


class _AdaptiveCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Calibrated probability wrapper that safely adapts internal CV on small folds."""

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        *,
        method: str = "sigmoid",
        cv: int = 3,
        ensemble: bool = True,
        random_state: int = 42,
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.ensemble = ensemble
        self.random_state = random_state

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> _AdaptiveCalibratedClassifier:
        if self.estimator is None:
            raise ValueError("estimator must not be None")
        if isinstance(self.cv, bool):
            raise ValueError("cv must be a positive integer or cross-validation splitter")
        if isinstance(self.cv, int):
            if self.cv < 2:
                raise ValueError("cv must be at least 2")
            _, counts = np.unique(y, return_counts=True)
            min_class_count = int(counts.min())
            if min_class_count < 2:
                raise ValueError(
                    "Need at least 2 samples per class for probability calibration"
                )
            effective_cv = min(self.cv, min_class_count)
            cv_splitter: Any = StratifiedKFold(
                n_splits=effective_cv,
                shuffle=True,
                random_state=self.random_state,
            )
        else:
            cv_splitter = self.cv

        calibrator = CalibratedClassifierCV(
            estimator=clone(self.estimator),
            method=self.method,
            cv=cv_splitter,
            ensemble=self.ensemble,
        )
        if sample_weight is not None:
            calibrator.fit(x, y, sample_weight=sample_weight)
        else:
            calibrator.fit(x, y)
        self.calibrator_ = calibrator
        self.classes_ = calibrator.classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.calibrator_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.calibrator_.predict(x)


def _split_calibration_params(
    params: dict[str, Any],
    *,
    default_cv: int = 3,
    default_method: str = "sigmoid",
    default_ensemble: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cal_kwargs: dict[str, Any] = {
        "cv": default_cv,
        "method": default_method,
        "ensemble": default_ensemble,
    }
    est_kwargs: dict[str, Any] = {}
    for key, value in params.items():
        if key in _CALIBRATION_KEYS:
            cal_kwargs[key] = value
        else:
            est_kwargs[key] = value
    return cal_kwargs, est_kwargs


def _build_logistic_regression(seed: int, params: dict[str, Any]) -> LogisticRegression:
    kwargs: dict[str, Any] = {
        "max_iter": 2000,
        "solver": "lbfgs",
        "random_state": seed,
    }
    kwargs.update(params)
    if _LOGREG_SUPPORTS_ALPHA and "C" in kwargs and "alpha" not in kwargs:
        c_val = kwargs.pop("C")
        if isinstance(c_val, bool) or not isinstance(c_val, (int, float)) or c_val <= 0:
            raise ValueError("C must be a positive number")
        kwargs["alpha"] = 1.0 / float(c_val)
    return LogisticRegression(**kwargs)


def _build_calibrated_linear_svc(
    seed: int, params: dict[str, Any]
) -> _AdaptiveCalibratedClassifier:
    cal_kwargs, est_kwargs = _split_calibration_params(
        params, default_cv=3, default_method="sigmoid", default_ensemble=True
    )
    svc_kwargs: dict[str, Any] = {
        "C": 1.0,
        "max_iter": 5000,
        "dual": "auto",
        "random_state": seed,
    }
    svc_kwargs.update(est_kwargs)
    return _AdaptiveCalibratedClassifier(
        estimator=LinearSVC(**svc_kwargs),
        random_state=seed,
        **cal_kwargs,
    )


def _build_rbf_svm(seed: int, params: dict[str, Any]) -> _AdaptiveCalibratedClassifier:
    cal_kwargs, est_kwargs = _split_calibration_params(
        params, default_cv=3, default_method="sigmoid", default_ensemble=False
    )
    svc_kwargs: dict[str, Any] = {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "random_state": seed,
    }
    svc_kwargs.update(est_kwargs)
    return _AdaptiveCalibratedClassifier(
        estimator=SVC(**svc_kwargs),
        random_state=seed,
        **cal_kwargs,
    )


def _build_shrinkage_lda(seed: int, params: dict[str, Any]) -> LinearDiscriminantAnalysis:
    del seed  # Shrinkage LDA is closed-form and deterministic
    kwargs: dict[str, Any] = {
        "solver": "lsqr",
        "shrinkage": "auto",
    }
    kwargs.update(params)
    return LinearDiscriminantAnalysis(**kwargs)


def _build_cosine_knn(seed: int, params: dict[str, Any]) -> KNeighborsClassifier:
    del seed  # Exact nearest-neighbor lookup is deterministic
    kwargs: dict[str, Any] = {
        "n_neighbors": 15,
        "metric": "cosine",
        "weights": "distance",
        "n_jobs": 1,
    }
    kwargs.update(params)
    return KNeighborsClassifier(**kwargs)


def _build_extra_trees(seed: int, params: dict[str, Any]) -> ExtraTreesClassifier:
    kwargs: dict[str, Any] = {
        "n_estimators": 200,
        "random_state": seed,
        "n_jobs": 1,
    }
    kwargs.update(params)
    return ExtraTreesClassifier(**kwargs)


def _build_random_forest(seed: int, params: dict[str, Any]) -> RandomForestClassifier:
    kwargs: dict[str, Any] = {
        "n_estimators": 200,
        "random_state": seed,
        "n_jobs": 1,
    }
    kwargs.update(params)
    return RandomForestClassifier(**kwargs)


def _build_lightgbm(seed: int, params: dict[str, Any]) -> Any:
    from lightgbm import LGBMClassifier

    kwargs: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": seed,
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    kwargs.update(params)
    return LGBMClassifier(**kwargs)


def _build_xgboost(seed: int, params: dict[str, Any]) -> Any:
    from xgboost import XGBClassifier

    use_cuda = False
    if "device" not in params:
        try:
            import torch

            use_cuda = torch.cuda.is_available()
        except ImportError:
            use_cuda = False

    kwargs: dict[str, Any] = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": 0,
    }
    if use_cuda:
        kwargs["device"] = "cuda"
    kwargs.update(params)
    return XGBClassifier(**kwargs)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    builder: Callable[[int, dict[str, Any]], Any]
    sweep_grid: tuple[dict[str, Any], ...]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        family="linear",
        builder=_build_logistic_regression,
        sweep_grid=({"C": 0.1}, {"C": 1.0}, {"C": 10.0}),
    ),
    "calibrated_linear_svc": ModelSpec(
        name="calibrated_linear_svc",
        family="linear",
        builder=_build_calibrated_linear_svc,
        sweep_grid=({"C": 0.1}, {"C": 1.0}, {"C": 10.0}),
    ),
    "rbf_svm": ModelSpec(
        name="rbf_svm",
        family="kernel",
        builder=_build_rbf_svm,
        sweep_grid=(
            {"C": 1.0, "gamma": "scale"},
            {"C": 3.0, "gamma": "scale"},
            {"C": 10.0, "gamma": "scale"},
        ),
    ),
    "shrinkage_lda": ModelSpec(
        name="shrinkage_lda",
        family="discriminant",
        builder=_build_shrinkage_lda,
        sweep_grid=({"shrinkage": "auto"}, {"shrinkage": 0.1}, {"shrinkage": 0.5}),
    ),
    "cosine_knn": ModelSpec(
        name="cosine_knn",
        family="instance_based",
        builder=_build_cosine_knn,
        sweep_grid=({"n_neighbors": 5}, {"n_neighbors": 15}, {"n_neighbors": 31}),
    ),
    "extra_trees": ModelSpec(
        name="extra_trees",
        family="bagging_ensemble",
        builder=_build_extra_trees,
        sweep_grid=(
            {"n_estimators": 200, "max_features": "sqrt"},
            {"n_estimators": 200, "max_features": 0.25},
        ),
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        family="bagging_ensemble",
        builder=_build_random_forest,
        sweep_grid=(
            {"n_estimators": 200, "max_features": "sqrt"},
            {"n_estimators": 200, "max_features": 0.25},
        ),
    ),
    "lightgbm": ModelSpec(
        name="lightgbm",
        family="boosting_ensemble",
        builder=_build_lightgbm,
        sweep_grid=(
            {"learning_rate": 0.05, "num_leaves": 31},
            {"learning_rate": 0.05, "num_leaves": 63},
        ),
    ),
    "xgboost": ModelSpec(
        name="xgboost",
        family="boosting_ensemble",
        builder=_build_xgboost,
        sweep_grid=(
            {"learning_rate": 0.05, "max_depth": 4},
            {"learning_rate": 0.05, "max_depth": 6},
        ),
    ),
}

def _build_model_families(
    registry: Mapping[str, ModelSpec],
) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for model_name, spec in registry.items():
        grouped.setdefault(spec.family, []).append(model_name)
    return {family: tuple(names) for family, names in grouped.items()}


MODEL_FAMILIES: dict[str, tuple[str, ...]] = _build_model_families(MODEL_REGISTRY)
ALL_MODELS: tuple[str, ...] = tuple(MODEL_REGISTRY.keys())


def list_models(family: str | None = None) -> tuple[str, ...]:
    if family is None:
        return ALL_MODELS
    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unknown model family {family!r}; choose from {tuple(MODEL_FAMILIES.keys())}"
        )
    return MODEL_FAMILIES[family]


def get_model_family(name: str) -> str:
    spec = MODEL_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Unknown model {name!r}; choose from {ALL_MODELS}")
    return spec.family


def get_sweep_grid(name: str) -> tuple[dict[str, Any], ...]:
    spec = MODEL_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Unknown model {name!r}; choose from {ALL_MODELS}")
    return tuple(dict(cfg) for cfg in spec.sweep_grid)


def build_model(
    name: str,
    seed: int = 42,
    params: Mapping[str, Any] | None = None,
) -> Any:
    spec = MODEL_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Unknown model {name!r}; choose from {ALL_MODELS}")
    if params is not None and not isinstance(params, Mapping):
        raise TypeError("params must be a mapping of hyperparameter names to values")
    return spec.builder(seed, dict(params) if params is not None else {})


def build_baseline_model(name: str, seed: int = 42) -> Any:
    if name not in VALID_MODELS:
        raise ValueError(f"Unknown baseline model {name!r}; choose from {VALID_MODELS}")
    return build_model(name, seed=seed)
