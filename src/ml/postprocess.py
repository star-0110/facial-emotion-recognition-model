from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .data import CLASS_NAMES
from .evaluation import LABELS, compute_metrics


VALID_CALIBRATORS = ("none", "temperature", "platt", "isotonic")
VALID_ADJUSTMENTS = ("none", "prior_adjustment", "logit_bias")


@dataclass(frozen=True)
class PostprocessConfig:
    """Hyperparameter bundle for OOF post-processing stages."""

    tau: float | None = None
    bias_bounds: tuple[float, float] = (-2.0, 2.0)
    bias_grid_size: int = 21
    bias_rounds: int = 3


def _resolve_postprocess_config(
    config: PostprocessConfig | None,
    *,
    tau: float | None,
    bias_bounds: tuple[float, float] | None,
    bias_grid_size: int | None,
    bias_rounds: int | None,
) -> PostprocessConfig:
    base = config if config is not None else PostprocessConfig()
    return PostprocessConfig(
        tau=base.tau if tau is None else tau,
        bias_bounds=base.bias_bounds if bias_bounds is None else bias_bounds,
        bias_grid_size=base.bias_grid_size if bias_grid_size is None else bias_grid_size,
        bias_rounds=base.bias_rounds if bias_rounds is None else bias_rounds,
    )


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    cm = np.bincount(
        y_true * n_classes + y_pred, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(np.float64)
    denom = (cm.sum(axis=1) + cm.sum(axis=0)).astype(np.float64)
    f1 = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(f1))


def _validate_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"Probabilities must be a non-empty 2D array (N, C>=2); got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities contain NaN or infinite values")
    if np.any(arr < 0.0):
        raise ValueError("Probabilities contain negative values")
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Probabilities contain a zero-sum row")
    return arr / row_sums


def _validate_labels(y: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.int64)
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(f"Labels must be a 1D array of length {n_samples}; got {arr.shape}")
    if np.any(arr < 0) or np.any(arr >= n_classes):
        raise ValueError(f"Labels must lie in [0, {n_classes - 1}]")
    return arr


def _validate_fold_indices(
    fold_indices: Sequence[Sequence[int]],
    n_samples: int,
) -> list[np.ndarray]:
    if len(fold_indices) < 2:
        raise ValueError("fold_indices must contain at least 2 folds for cross-fitting")
    folds: list[np.ndarray] = []
    seen = np.zeros(n_samples, dtype=bool)
    for fold_idx, raw_indices in enumerate(fold_indices):
        idx_arr = np.asarray(raw_indices)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError(f"Fold #{fold_idx} indices must be a non-empty 1D sequence")
        if idx_arr.dtype == bool or not np.issubdtype(idx_arr.dtype, np.integer):
            raise ValueError(f"Fold #{fold_idx} indices must be integers")
        idx_int = idx_arr.astype(np.int64, copy=False)
        if np.any(idx_int < 0) or np.any(idx_int >= n_samples):
            raise ValueError(f"Fold #{fold_idx} contains out-of-range indices for N={n_samples}")
        if np.unique(idx_int).size != idx_int.size or np.any(seen[idx_int]):
            raise ValueError("fold_indices must contain disjoint indices without duplicates")
        seen[idx_int] = True
        folds.append(idx_int)
    if not np.all(seen):
        raise ValueError(f"fold_indices must partition all indices 0..{n_samples - 1}")
    return folds


def _probs_to_log_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.clip(probs, eps, 1.0))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _shift_log_probs(
    probs: np.ndarray,
    bias: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    validated = _validate_probs(probs)
    bias_arr = np.asarray(bias, dtype=np.float64)
    if bias_arr.ndim != 1 or bias_arr.shape[0] != validated.shape[1]:
        raise ValueError(
            f"Expected {validated.shape[1]} bias entries to match probability columns; "
            f"got shape {bias_arr.shape}"
        )
    if not np.all(np.isfinite(bias_arr)):
        raise ValueError("Bias vector must contain only finite values")
    return _probs_to_log_probs(validated, eps=eps) + bias_arr[None, :]


def apply_logit_bias(
    probs: np.ndarray,
    bias: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply an additive per-class logit bias to probabilities and re-normalize via softmax."""
    return _softmax(_shift_log_probs(probs, bias, eps=eps))


def parse_postprocess_spec(spec: str) -> tuple[str, str]:
    """Parse a post-processing spec such as 'temperature+logit_bias' into (calibrator, adjustment)."""
    tokens = [tok.strip() for tok in spec.split("+") if tok.strip()]
    if not tokens:
        raise ValueError(f"Unknown postprocess specification: {spec!r}")
    if tokens == ["none"]:
        return ("none", "none")

    calibrators: list[str] = []
    adjustments: list[str] = []
    for tok in tokens:
        if tok == "none":
            continue
        if tok in VALID_CALIBRATORS:
            calibrators.append(tok)
        elif tok in VALID_ADJUSTMENTS:
            adjustments.append(tok)
        else:
            valid = sorted(set(VALID_CALIBRATORS) | set(VALID_ADJUSTMENTS))
            raise ValueError(
                f"Unknown postprocess method {tok!r} in {spec!r}; choose from {valid}"
            )

    if len(calibrators) > 1:
        raise ValueError(f"Multiple calibrators specified in {spec!r}: {calibrators}")
    if len(adjustments) > 1:
        raise ValueError(f"Multiple adjustments specified in {spec!r}: {adjustments}")

    cal = calibrators[0] if calibrators else "none"
    adj = adjustments[0] if adjustments else "none"
    return (cal, adj)


class TemperatureScaler:
    """Scalar temperature scaling minimizing OOF multi-class negative log-likelihood."""

    def __init__(self, bounds: tuple[float, float] = (0.05, 10.0), eps: float = 1e-12) -> None:
        self.bounds = bounds
        self.eps = eps
        self.temperature_: float = 1.0

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> TemperatureScaler:
        probs = _validate_probs(oof_probs)
        y = _validate_labels(y_true, probs.shape[0], probs.shape[1])
        log_probs = _probs_to_log_probs(probs, eps=self.eps)
        row_idx = np.arange(probs.shape[0])

        def nll(temp: float) -> float:
            scaled_lsm = log_softmax(log_probs / float(temp), axis=1)
            return float(-np.mean(scaled_lsm[row_idx, y]))

        base_nll = nll(1.0)
        res = minimize_scalar(nll, bounds=self.bounds, method="bounded")
        opt_temp = float(res.x)
        self.temperature_ = opt_temp if nll(opt_temp) <= base_nll else 1.0
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        validated = _validate_probs(probs)
        log_probs = _probs_to_log_probs(validated, eps=self.eps)
        return _softmax(log_probs / self.temperature_)

    def to_dict(self) -> dict[str, Any]:
        return {"method": "temperature", "temperature": float(self.temperature_)}


class PlattCalibrator:
    """Multinomial Platt / logistic calibration fit on OOF log-probabilities."""

    def __init__(self, max_iter: int = 2000, eps: float = 1e-12) -> None:
        self.max_iter = max_iter
        self.eps = eps
        self.model_: LogisticRegression | None = None
        self.n_classes_: int = len(CLASS_NAMES)

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> PlattCalibrator:
        probs = _validate_probs(oof_probs)
        y = _validate_labels(y_true, probs.shape[0], probs.shape[1])
        if np.unique(y).size < 2:
            raise ValueError("PlattCalibrator requires at least 2 distinct classes in y_true")
        self.n_classes_ = probs.shape[1]
        log_probs = _probs_to_log_probs(probs, eps=self.eps)
        model = LogisticRegression(max_iter=self.max_iter, solver="lbfgs")
        model.fit(log_probs, y)
        self.model_ = model
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PlattCalibrator must be fit before calling transform")
        validated = _validate_probs(probs)
        if validated.shape[1] != self.n_classes_:
            raise ValueError(
                f"Expected {self.n_classes_} probability columns; got {validated.shape[1]}"
            )
        log_probs = _probs_to_log_probs(validated, eps=self.eps)
        raw = self.model_.predict_proba(log_probs)
        aligned = np.zeros((validated.shape[0], self.n_classes_), dtype=np.float64)
        for local_idx, cls in enumerate(self.model_.classes_):
            aligned[:, int(cls)] = raw[:, local_idx]
        row_sums = aligned.sum(axis=1, keepdims=True)
        aligned = np.where(
            row_sums > 0.0,
            aligned / np.where(row_sums > 0.0, row_sums, 1.0),
            1.0 / self.n_classes_,
        )
        return aligned

    def to_dict(self) -> dict[str, Any]:
        if self.model_ is None:
            return {"method": "platt", "fitted": False}
        return {
            "method": "platt",
            "classes": [int(c) for c in self.model_.classes_],
            "intercept": [float(v) for v in self.model_.intercept_],
        }


class IsotonicCalibrator:
    """One-vs-rest per-class isotonic regression calibration with safe renormalization."""

    def __init__(self) -> None:
        self.calibrators_: list[IsotonicRegression] = []
        self.n_classes_: int = len(CLASS_NAMES)

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> IsotonicCalibrator:
        probs = _validate_probs(oof_probs)
        y = _validate_labels(y_true, probs.shape[0], probs.shape[1])
        self.n_classes_ = probs.shape[1]
        self.calibrators_ = []
        for cls in range(self.n_classes_):
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(probs[:, cls], (y == cls).astype(np.float64))
            self.calibrators_.append(iso)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.calibrators_:
            raise RuntimeError("IsotonicCalibrator must be fit before calling transform")
        validated = _validate_probs(probs)
        if validated.shape[1] != self.n_classes_:
            raise ValueError(
                f"Expected {self.n_classes_} probability columns; got {validated.shape[1]}"
            )
        cols = [
            np.clip(np.asarray(iso.predict(validated[:, cls]), dtype=np.float64), 0.0, 1.0)
            for cls, iso in enumerate(self.calibrators_)
        ]
        stacked = np.column_stack(cols)
        row_sums = stacked.sum(axis=1, keepdims=True)
        zero_rows = row_sums[:, 0] <= 1e-12
        if np.any(zero_rows):
            stacked[zero_rows] = 1.0 / float(self.n_classes_)
            row_sums = stacked.sum(axis=1, keepdims=True)
        return stacked / row_sums

    def to_dict(self) -> dict[str, Any]:
        return {"method": "isotonic", "n_classes": int(self.n_classes_)}


class PriorLogitAdjuster:
    """Post-hoc prior logit adjustment: ``log(p + eps) - tau * log(priors + eps)``."""

    def __init__(
        self,
        tau: float | None = None,
        tau_grid: Sequence[float] | None = None,
        eps: float = 1e-12,
    ) -> None:
        self.tau = tau
        self.tau_grid = tau_grid
        self.eps = eps
        self.tau_: float = 0.0
        self.priors_: np.ndarray | None = None

    def effective_bias(self) -> np.ndarray | None:
        """Return the fitted per-class additive logit bias vector, or None if unfitted."""
        if self.priors_ is None:
            return None
        log_priors = np.log(np.clip(self.priors_, self.eps, 1.0))
        return -self.tau_ * log_priors

    def _effective_bias(self) -> np.ndarray:
        bias = self.effective_bias()
        if bias is None:
            raise RuntimeError("PriorLogitAdjuster must be fit before calling transform")
        return bias

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> PriorLogitAdjuster:
        probs = _validate_probs(oof_probs)
        n_classes = probs.shape[1]
        y = _validate_labels(y_true, probs.shape[0], n_classes)

        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        priors = counts / float(y.shape[0])
        self.priors_ = priors

        if self.tau is not None:
            self.tau_ = float(self.tau)
            return self

        log_probs = _probs_to_log_probs(probs, eps=self.eps)
        log_priors = np.log(np.clip(priors, self.eps, 1.0))

        grid = (
            list(self.tau_grid)
            if self.tau_grid is not None
            else np.linspace(0.0, 2.0, 41).tolist()
        )
        best_tau = 0.0
        best_f1 = _fast_macro_f1(y, np.argmax(log_probs, axis=1), n_classes)
        for cand_tau in grid:
            adjusted = log_probs - float(cand_tau) * log_priors[None, :]
            preds = np.argmax(adjusted, axis=1)
            f1 = _fast_macro_f1(y, preds, n_classes)
            if f1 > best_f1 + 1e-9:
                best_f1 = f1
                best_tau = float(cand_tau)
        self.tau_ = best_tau
        return self

    def transform_logits(self, probs: np.ndarray) -> np.ndarray:
        return _shift_log_probs(probs, self._effective_bias(), eps=self.eps)

    def transform_proba(self, probs: np.ndarray) -> np.ndarray:
        return apply_logit_bias(probs, self._effective_bias(), eps=self.eps)

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return np.argmax(self.transform_logits(probs), axis=1).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        priors_list = [] if self.priors_ is None else [float(v) for v in self.priors_]
        priors_map = (
            {CLASS_NAMES[i]: priors_list[i] for i in range(len(CLASS_NAMES))}
            if len(priors_list) == len(CLASS_NAMES)
            else {str(i): v for i, v in enumerate(priors_list)}
        )
        return {
            "method": "prior_adjustment",
            "tau": float(self.tau_),
            "priors": priors_map,
        }


class LogitBiasOptimizer:
    """Deterministic coordinate-search per-class logit-bias optimization for Macro-F1."""

    def __init__(
        self,
        bounds: tuple[float, float] = (-2.0, 2.0),
        n_grid: int = 21,
        n_rounds: int = 3,
        min_gain: float = 1e-6,
        eps: float = 1e-12,
    ) -> None:
        self.bounds = bounds
        self.n_grid = n_grid
        self.n_rounds = n_rounds
        self.min_gain = min_gain
        self.eps = eps
        self.bias_: np.ndarray | None = None
        self.base_macro_f1_: float = 0.0
        self.tuned_macro_f1_: float = 0.0

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> LogitBiasOptimizer:
        probs = _validate_probs(oof_probs)
        n_classes = probs.shape[1]
        y = _validate_labels(y_true, probs.shape[0], n_classes)
        log_probs = _probs_to_log_probs(probs, eps=self.eps)

        bias = np.zeros(n_classes, dtype=np.float64)
        base_f1 = _fast_macro_f1(y, np.argmax(log_probs, axis=1), n_classes)
        best_f1 = base_f1
        grid = np.linspace(self.bounds[0], self.bounds[1], self.n_grid)

        for _ in range(self.n_rounds):
            improved_in_round = False
            for cls in range(n_classes):
                best_v = float(bias[cls])
                for cand_v in grid:
                    cand_bias = bias.copy()
                    cand_bias[cls] = float(cand_v)
                    preds = np.argmax(log_probs + cand_bias[None, :], axis=1)
                    f1 = _fast_macro_f1(y, preds, n_classes)
                    if f1 > best_f1 + self.min_gain:
                        best_f1 = f1
                        best_v = float(cand_v)
                        improved_in_round = True
                bias[cls] = best_v
            if not improved_in_round:
                break

        # Median-centering preserves argmax invariance while keeping biases well-scaled
        bias = bias - float(np.median(bias))
        final_f1 = _fast_macro_f1(y, np.argmax(log_probs + bias[None, :], axis=1), n_classes)
        if final_f1 < base_f1:
            bias = np.zeros(n_classes, dtype=np.float64)
            final_f1 = base_f1

        self.bias_ = bias
        self.base_macro_f1_ = base_f1
        self.tuned_macro_f1_ = final_f1
        return self

    def transform_logits(self, probs: np.ndarray) -> np.ndarray:
        if self.bias_ is None:
            raise RuntimeError("LogitBiasOptimizer must be fit before calling transform")
        return _shift_log_probs(probs, self.bias_, eps=self.eps)

    def transform_proba(self, probs: np.ndarray) -> np.ndarray:
        if self.bias_ is None:
            raise RuntimeError("LogitBiasOptimizer must be fit before calling transform")
        return apply_logit_bias(probs, self.bias_, eps=self.eps)

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return np.argmax(self.transform_logits(probs), axis=1).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        bias_list = [] if self.bias_ is None else [float(v) for v in self.bias_]
        bias_map = (
            {CLASS_NAMES[i]: bias_list[i] for i in range(len(CLASS_NAMES))}
            if len(bias_list) == len(CLASS_NAMES)
            else {str(i): v for i, v in enumerate(bias_list)}
        )
        return {
            "method": "logit_bias",
            "bias": bias_map,
            "bias_vector": bias_list,
        }


class PostprocessPipeline:
    """Reusable OOF post-processing pipeline combining optional calibration and logit adjustment."""

    def __init__(
        self,
        method: str = "none",
        *,
        config: PostprocessConfig | None = None,
        tau: float | None = None,
        bias_bounds: tuple[float, float] | None = None,
        bias_grid_size: int | None = None,
        bias_rounds: int | None = None,
    ) -> None:
        self.method = method
        self.calibrator_name, self.adjustment_name = parse_postprocess_spec(method)
        self.config = _resolve_postprocess_config(
            config,
            tau=tau,
            bias_bounds=bias_bounds,
            bias_grid_size=bias_grid_size,
            bias_rounds=bias_rounds,
        )
        self.tau = self.config.tau
        self.bias_bounds = self.config.bias_bounds
        self.bias_grid_size = self.config.bias_grid_size
        self.bias_rounds = self.config.bias_rounds
        self.calibrator_: Any = None
        self.adjuster_: Any = None

    def fit(self, oof_probs: np.ndarray, y_true: np.ndarray) -> PostprocessPipeline:
        probs = _validate_probs(oof_probs)
        y = _validate_labels(y_true, probs.shape[0], probs.shape[1])

        working = probs
        if self.calibrator_name == "temperature":
            self.calibrator_ = TemperatureScaler().fit(working, y)
            working = self.calibrator_.transform(working)
        elif self.calibrator_name == "platt":
            self.calibrator_ = PlattCalibrator().fit(working, y)
            working = self.calibrator_.transform(working)
        elif self.calibrator_name == "isotonic":
            self.calibrator_ = IsotonicCalibrator().fit(working, y)
            working = self.calibrator_.transform(working)
        else:
            self.calibrator_ = None

        if self.adjustment_name == "prior_adjustment":
            self.adjuster_ = PriorLogitAdjuster(tau=self.tau).fit(working, y)
        elif self.adjustment_name == "logit_bias":
            self.adjuster_ = LogitBiasOptimizer(
                bounds=self.bias_bounds,
                n_grid=self.bias_grid_size,
                n_rounds=self.bias_rounds,
            ).fit(working, y)
        else:
            self.adjuster_ = None

        return self

    def transform_proba(self, probs: np.ndarray) -> np.ndarray:
        working = _validate_probs(probs)
        if self.calibrator_ is not None:
            working = self.calibrator_.transform(working)
        if self.adjuster_ is not None:
            working = self.adjuster_.transform_proba(working)
        return working

    def predict(self, probs: np.ndarray) -> np.ndarray:
        working = _validate_probs(probs)
        if self.calibrator_ is not None:
            working = self.calibrator_.transform(working)
        if self.adjuster_ is not None:
            return self.adjuster_.predict(working)
        return np.argmax(working, axis=1).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "calibrator": (
                self.calibrator_.to_dict() if self.calibrator_ is not None else {"method": "none"}
            ),
            "adjustment": (
                self.adjuster_.to_dict() if self.adjuster_ is not None else {"method": "none"}
            ),
        }


def evaluate_oof_postprocess(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    method: str = "none",
    config: PostprocessConfig | None = None,
    fold_indices: Sequence[Sequence[int]] | None = None,
    tau: float | None = None,
    bias_bounds: tuple[float, float] | None = None,
    bias_grid_size: int | None = None,
    bias_rounds: int | None = None,
) -> dict[str, Any]:
    """Fit OOF post-processing and report before/after metrics.

    When ``fold_indices`` is provided, performs nested out-of-fold cross-fitting so
    every sample's ``after`` probability is predicted by a post-processor fit strictly
    on complementary folds (eliminating in-sample post-processing overfitting).
    """
    probs = _validate_probs(oof_probs)
    if probs.shape[1] != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} class probability columns; got {probs.shape[1]}")
    y = _validate_labels(y_true, probs.shape[0], probs.shape[1])

    resolved_config = _resolve_postprocess_config(
        config,
        tau=tau,
        bias_bounds=bias_bounds,
        bias_grid_size=bias_grid_size,
        bias_rounds=bias_rounds,
    )

    before_preds = np.argmax(probs, axis=1).astype(np.int64)
    before_metrics = compute_metrics(y, before_preds)
    before_ll = float(log_loss(y, probs, labels=list(LABELS)))

    if fold_indices is not None:
        validated_folds = _validate_fold_indices(fold_indices, probs.shape[0])
        after_probs = np.empty_like(probs, dtype=np.float64)
        after_preds = np.empty(probs.shape[0], dtype=np.int64)
        for val_idx in validated_folds:
            train_mask = np.ones(probs.shape[0], dtype=bool)
            train_mask[val_idx] = False
            fold_pipeline = PostprocessPipeline(
                method=method, config=resolved_config
            ).fit(probs[train_mask], y[train_mask])
            after_probs[val_idx] = fold_pipeline.transform_proba(probs[val_idx])
            after_preds[val_idx] = fold_pipeline.predict(probs[val_idx])

        # Fit final pipeline on full OOF strictly to report fitted parameters for downstream inference
        pipeline = PostprocessPipeline(method=method, config=resolved_config).fit(probs, y)
        evaluation_mode = "cross_fitted_oof"
    else:
        pipeline = PostprocessPipeline(method=method, config=resolved_config).fit(probs, y)
        after_probs = pipeline.transform_proba(probs)
        after_preds = pipeline.predict(probs)
        evaluation_mode = "in_sample"

    after_metrics = compute_metrics(y, after_preds)
    after_ll = float(log_loss(y, after_probs, labels=list(LABELS)))

    delta = {
        key: float(after_metrics[key] - before_metrics[key])
        for key in (
            "macro_f1",
            "excl_neutral_macro_f1",
            "disgust_recall",
            "fear_recall",
            "accuracy",
        )
    }
    fitted_params = pipeline.to_dict()

    return {
        "method": method,
        "calibrator": pipeline.calibrator_name,
        "adjustment": pipeline.adjustment_name,
        "evaluation_mode": evaluation_mode,
        "before": before_metrics,
        "after": after_metrics,
        "delta": delta,
        "before_log_loss": before_ll,
        "after_log_loss": after_ll,
        "params": fitted_params,
        "fitted_params": fitted_params,
        "probabilities": after_probs,
        "predictions": after_preds,
    }
