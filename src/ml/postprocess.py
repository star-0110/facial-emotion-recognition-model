from __future__ import annotations

from collections.abc import Sequence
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


def _probs_to_log_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.clip(probs, eps, 1.0))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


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
        aligned = np.where(row_sums > 0.0, aligned / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / self.n_classes_)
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
        if self.priors_ is None:
            raise RuntimeError("PriorLogitAdjuster must be fit before calling transform")
        validated = _validate_probs(probs)
        if validated.shape[1] != self.priors_.shape[0]:
            raise ValueError(
                f"Expected {self.priors_.shape[0]} probability columns; got {validated.shape[1]}"
            )
        log_probs = _probs_to_log_probs(validated, eps=self.eps)
        log_priors = np.log(np.clip(self.priors_, self.eps, 1.0))
        return log_probs - self.tau_ * log_priors[None, :]

    def transform_proba(self, probs: np.ndarray) -> np.ndarray:
        return _softmax(self.transform_logits(probs))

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
        validated = _validate_probs(probs)
        if validated.shape[1] != self.bias_.shape[0]:
            raise ValueError(
                f"Expected {self.bias_.shape[0]} probability columns; got {validated.shape[1]}"
            )
        return _probs_to_log_probs(validated, eps=self.eps) + self.bias_[None, :]

    def transform_proba(self, probs: np.ndarray) -> np.ndarray:
        return _softmax(self.transform_logits(probs))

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
        tau: float | None = None,
        bias_bounds: tuple[float, float] = (-2.0, 2.0),
        bias_grid_size: int = 21,
        bias_rounds: int = 3,
    ) -> None:
        self.method = method
        self.calibrator_name, self.adjustment_name = parse_postprocess_spec(method)
        self.tau = tau
        self.bias_bounds = bias_bounds
        self.bias_grid_size = bias_grid_size
        self.bias_rounds = bias_rounds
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
    tau: float | None = None,
    bias_bounds: tuple[float, float] = (-2.0, 2.0),
    bias_grid_size: int = 21,
    bias_rounds: int = 3,
) -> dict[str, Any]:
    """Fit OOF post-processing strictly on OOF predictions and report before/after metrics."""
    probs = _validate_probs(oof_probs)
    if probs.shape[1] != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} class probability columns; got {probs.shape[1]}")
    y = _validate_labels(y_true, probs.shape[0], probs.shape[1])

    before_preds = np.argmax(probs, axis=1).astype(np.int64)
    before_metrics = compute_metrics(y, before_preds)
    before_ll = float(log_loss(y, probs, labels=list(LABELS)))

    pipeline = PostprocessPipeline(
        method=method,
        tau=tau,
        bias_bounds=bias_bounds,
        bias_grid_size=bias_grid_size,
        bias_rounds=bias_rounds,
    ).fit(probs, y)

    after_probs = pipeline.transform_proba(probs)
    after_preds = pipeline.predict(probs)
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

    return {
        "method": method,
        "calibrator": pipeline.calibrator_name,
        "adjustment": pipeline.adjustment_name,
        "before": before_metrics,
        "after": after_metrics,
        "delta": delta,
        "before_log_loss": before_ll,
        "after_log_loss": after_ll,
        "params": pipeline.to_dict(),
        "probabilities": after_probs,
        "predictions": after_preds,
    }
