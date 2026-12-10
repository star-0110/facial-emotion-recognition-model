from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import inspect
from numbers import Real
from typing import Any

import numpy as np
from imblearn.base import BaseSampler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, RandomOverSampler, SMOTE
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler, TomekLinks
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval

from . import models as _ml_models
from .evaluation import LABELS, compute_metrics
from .features import build_feature_pipeline


VALID_WEIGHTING_STRATEGIES = (
    "unweighted",
    "balanced",
    "inverse_sqrt",
    "effective_number",
)
VALID_OVERSAMPLERS = (
    "random_oversampler",
    "smote",
    "borderline_smote",
    "adasyn",
    "embedding_mixup",
    "embedding_jitter",
)
VALID_UNDERSAMPLERS = (
    "random_undersampler",
    "tomek_links",
    "enn",
    "smote_tomek",
    "smote_enn",
)
VALID_SAMPLERS = ("none",) + VALID_OVERSAMPLERS + VALID_UNDERSAMPLERS


def compute_class_weights(
    y: np.ndarray,
    strategy: str = "unweighted",
    beta: float = 0.999,
) -> dict[int, float]:
    """Compute per-class cost-sensitive weights strictly from training labels.

    Strategies:
      - ``unweighted``: 1.0 for every present class.
      - ``balanced``: ``N / (K * n_c)`` (standard sklearn balanced formula).
      - ``inverse_sqrt``: ``1 / sqrt(n_c)``, normalized so mean class weight equals 1.0.
      - ``effective_number``: Cui et al. (2019) ``(1 - beta) / (1 - beta**n_c)``,
        normalized so mean class weight across present classes equals 1.0.
    """
    if strategy not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unknown weighting strategy {strategy!r}; choose from {VALID_WEIGHTING_STRATEGIES}"
        )
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("Labels y must be a non-empty 1D array")
    y_arr = y_arr.astype(np.int64, copy=False)

    classes, counts = np.unique(y_arr, return_counts=True)
    counts_f = counts.astype(np.float64)
    n_total = float(y_arr.size)
    n_classes = float(classes.size)

    if strategy == "unweighted":
        weights = np.ones(classes.size, dtype=np.float64)
    elif strategy == "balanced":
        weights = n_total / (n_classes * counts_f)
    elif strategy == "inverse_sqrt":
        raw = 1.0 / np.sqrt(counts_f)
        weights = raw / float(np.mean(raw))
    else:  # effective_number
        if not (0.0 < float(beta) < 1.0):
            raise ValueError(f"effective_number beta must lie strictly in (0, 1); got {beta!r}")
        beta_f = float(beta)
        effective_num = -np.expm1(counts_f * np.log(beta_f))
        raw = (1.0 - beta_f) / effective_num
        weights = raw / float(np.mean(raw))

    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def compute_sample_weights(
    y: np.ndarray,
    strategy: str = "unweighted",
    beta: float = 0.999,
) -> np.ndarray:
    """Map per-class weights onto each sample in ``y``."""
    y_arr = np.asarray(y)
    class_weights = compute_class_weights(y_arr, strategy=strategy, beta=beta)
    y_int = y_arr.astype(np.int64, copy=False)
    sample_weights = np.empty(y_int.shape[0], dtype=np.float64)
    for cls, weight in class_weights.items():
        sample_weights[y_int == cls] = weight
    return sample_weights


def _safe_l2_normalize(vectors: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    zero_mask = norms[:, 0] <= 1e-12
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = vectors / safe_norms
    if np.any(zero_mask) and fallback is not None:
        fb_norm = np.linalg.norm(fallback, axis=1, keepdims=True)
        fb_safe = fallback / np.where(fb_norm > 1e-12, fb_norm, 1.0)
        normalized[zero_mask] = fb_safe[zero_mask]
    return normalized


class EmbeddingMixupSampler(BaseOverSampler):
    """Intra-class convex-combination oversampler in embedding space.

    Generates synthetic embeddings ``lam * x_i + (1 - lam) * x_j`` with
    ``lam ~ Beta(alpha, alpha)`` strictly within each minority class and
    optionally re-projects onto the unit hypersphere.
    """

    _parameter_constraints: dict = {
        **BaseOverSampler._parameter_constraints,
        "alpha": [Interval(Real, 0.0, None, closed="neither")],
        "l2_normalize": ["boolean"],
    }

    def __init__(
        self,
        *,
        sampling_strategy="auto",
        alpha: float = 0.4,
        l2_normalize: bool = True,
        random_state=None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.alpha = alpha
        self.l2_normalize = l2_normalize
        self.random_state = random_state

    def _fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = check_random_state(self.random_state)
        x_arr = np.asarray(X)
        y_arr = np.asarray(y)

        synth_x_parts: list[np.ndarray] = []
        synth_y_parts: list[np.ndarray] = []

        for class_label, n_samples in self.sampling_strategy_.items():
            n_to_gen = int(n_samples)
            if n_to_gen <= 0:
                continue
            class_x = x_arr[y_arr == class_label].astype(np.float64, copy=False)
            n_class = class_x.shape[0]
            idx_a = rng.randint(0, n_class, size=n_to_gen)
            if n_class >= 2:
                offsets = rng.randint(1, n_class, size=n_to_gen)
                idx_b = (idx_a + offsets) % n_class
            else:
                idx_b = idx_a
            lam = rng.beta(self.alpha, self.alpha, size=(n_to_gen, 1))
            mixed = lam * class_x[idx_a] + (1.0 - lam) * class_x[idx_b]
            if self.l2_normalize:
                mixed = _safe_l2_normalize(mixed, fallback=class_x[idx_a])
            synth_x_parts.append(mixed.astype(x_arr.dtype, copy=False))
            synth_y_parts.append(np.full(n_to_gen, class_label, dtype=y_arr.dtype))

        if not synth_x_parts:
            return x_arr.copy(), y_arr.copy()
        return (
            np.vstack([x_arr, *synth_x_parts]),
            np.concatenate([y_arr, *synth_y_parts]),
        )


class EmbeddingJitterSampler(BaseOverSampler):
    """Minority-class replication plus isotropic Gaussian jitter in embedding space."""

    _parameter_constraints: dict = {
        **BaseOverSampler._parameter_constraints,
        "noise_std": [Interval(Real, 0.0, None, closed="left")],
        "l2_normalize": ["boolean"],
    }

    def __init__(
        self,
        *,
        sampling_strategy="auto",
        noise_std: float = 0.05,
        l2_normalize: bool = True,
        random_state=None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.noise_std = noise_std
        self.l2_normalize = l2_normalize
        self.random_state = random_state

    def _fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = check_random_state(self.random_state)
        x_arr = np.asarray(X)
        y_arr = np.asarray(y)

        synth_x_parts: list[np.ndarray] = []
        synth_y_parts: list[np.ndarray] = []

        for class_label, n_samples in self.sampling_strategy_.items():
            n_to_gen = int(n_samples)
            if n_to_gen <= 0:
                continue
            class_x = x_arr[y_arr == class_label].astype(np.float64, copy=False)
            idx = rng.randint(0, class_x.shape[0], size=n_to_gen)
            base = class_x[idx]
            if self.noise_std > 0.0:
                noise = rng.normal(loc=0.0, scale=self.noise_std, size=base.shape)
                jittered = base + noise
            else:
                jittered = base.copy()
            if self.l2_normalize:
                jittered = _safe_l2_normalize(jittered, fallback=base)
            synth_x_parts.append(jittered.astype(x_arr.dtype, copy=False))
            synth_y_parts.append(np.full(n_to_gen, class_label, dtype=y_arr.dtype))

        if not synth_x_parts:
            return x_arr.copy(), y_arr.copy()
        return (
            np.vstack([x_arr, *synth_x_parts]),
            np.concatenate([y_arr, *synth_y_parts]),
        )


def _resolve_oversample_k(
    name: str,
    requested_k: int | None,
    default_k: int,
    y_train: np.ndarray | None,
) -> int:
    k = default_k if requested_k is None else int(requested_k)
    if k < 1:
        raise ValueError(f"k_neighbors must be a positive integer; got {k}")
    if y_train is None:
        return k
    _, counts = np.unique(np.asarray(y_train, dtype=np.int64), return_counts=True)
    min_count = int(counts.min())
    if min_count < 2:
        raise ValueError(
            f"Sampler {name!r} requires at least 2 samples per class in each training fold; "
            f"got min class count {min_count}"
        )
    return min(k, min_count - 1)


def _resolve_enn_k(
    requested_k: int | None,
    default_k: int,
    y_train: np.ndarray | None,
) -> int:
    k = default_k if requested_k is None else int(requested_k)
    if k < 1:
        raise ValueError(f"k_neighbors must be a positive integer; got {k}")
    if y_train is None:
        return k
    n_samples = int(np.asarray(y_train).size)
    if n_samples < 2:
        return 1
    return min(k, n_samples - 1)


def build_sampler(
    name: str,
    *,
    seed: int = 42,
    k_neighbors: int | None = None,
    y_train: np.ndarray | None = None,
    mixup_alpha: float = 0.4,
    jitter_std: float = 0.05,
    l2_normalize: bool = True,
) -> BaseSampler | None:
    """Build an imblearn-compatible sampler for strictly in-fold resampling."""
    if name not in VALID_SAMPLERS:
        raise ValueError(f"Unknown sampler {name!r}; choose from {VALID_SAMPLERS}")
    if name == "none":
        return None
    if name == "random_oversampler":
        return RandomOverSampler(random_state=seed)
    if name == "smote":
        eff_k = _resolve_oversample_k(name, k_neighbors, default_k=5, y_train=y_train)
        return SMOTE(random_state=seed, k_neighbors=eff_k)
    if name == "borderline_smote":
        eff_k = _resolve_oversample_k(name, k_neighbors, default_k=5, y_train=y_train)
        m_neighbors = 10
        if y_train is not None:
            m_neighbors = min(10, max(1, int(np.asarray(y_train).size) - 1))
        return BorderlineSMOTE(
            random_state=seed,
            k_neighbors=eff_k,
            m_neighbors=m_neighbors,
        )
    if name == "adasyn":
        eff_k = _resolve_oversample_k(name, k_neighbors, default_k=5, y_train=y_train)
        return ADASYN(random_state=seed, n_neighbors=eff_k)
    if name == "embedding_mixup":
        return EmbeddingMixupSampler(
            alpha=mixup_alpha,
            l2_normalize=l2_normalize,
            random_state=seed,
        )
    if name == "embedding_jitter":
        return EmbeddingJitterSampler(
            noise_std=jitter_std,
            l2_normalize=l2_normalize,
            random_state=seed,
        )
    if name == "random_undersampler":
        return RandomUnderSampler(random_state=seed)
    if name == "tomek_links":
        return TomekLinks()
    if name == "enn":
        eff_k = _resolve_enn_k(k_neighbors, default_k=3, y_train=y_train)
        return EditedNearestNeighbours(n_neighbors=eff_k)
    if name == "smote_tomek":
        eff_k = _resolve_oversample_k(name, k_neighbors, default_k=5, y_train=y_train)
        return SMOTETomek(
            random_state=seed,
            smote=SMOTE(random_state=seed, k_neighbors=eff_k),
            tomek=TomekLinks(),
        )
    if name == "smote_enn":
        eff_k = _resolve_oversample_k(name, k_neighbors, default_k=5, y_train=y_train)
        eff_enn_k = _resolve_enn_k(None, default_k=3, y_train=y_train)
        return SMOTEENN(
            random_state=seed,
            smote=SMOTE(random_state=seed, k_neighbors=eff_k),
            enn=EditedNearestNeighbours(n_neighbors=eff_enn_k),
        )
    raise ValueError(f"Unknown sampler {name!r}; choose from {VALID_SAMPLERS}")


def get_available_models() -> tuple[str, ...]:
    """Return available model names from src.ml.models (compatible with Slice 1 and Slice 2)."""
    all_models = getattr(_ml_models, "ALL_MODELS", None)
    if all_models:
        return tuple(all_models)
    return tuple(getattr(_ml_models, "VALID_MODELS"))


def _build_classifier(model_name: str, seed: int = 42):
    """Build classifier using build_model (if present) or build_baseline_model."""
    builder = getattr(_ml_models, "build_model", None)
    if callable(builder):
        try:
            return builder(model_name, seed=seed)
        except TypeError:
            return builder(model_name, seed)
    return _ml_models.build_baseline_model(model_name, seed)


def _supports_sample_weight(estimator: Any) -> bool:
    try:
        params = inspect.signature(estimator.fit).parameters
    except (TypeError, ValueError):
        return False
    return "sample_weight" in params


def _supports_class_weight(estimator: Any) -> bool:
    try:
        return "class_weight" in estimator.get_params()
    except Exception:
        return False


def _validate_weighting_support(estimator: Any, model_name: str, weighting: str) -> None:
    if weighting not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unknown weighting strategy {weighting!r}; choose from {VALID_WEIGHTING_STRATEGIES}"
        )
    if weighting == "unweighted":
        return
    if not (_supports_sample_weight(estimator) or _supports_class_weight(estimator)):
        raise ValueError(
            f"Model {model_name!r} ({type(estimator).__name__}) does not support cost-sensitive "
            "weighting (neither sample_weight nor class_weight is accepted)."
        )


class _InFoldWeightedClassifier(BaseEstimator, ClassifierMixin):
    """Internal classifier adapter applying fold-local cost-sensitive weights after resampling."""

    def __init__(
        self,
        estimator: Any,
        weighting: str = "unweighted",
        effective_beta: float = 0.999,
        model_name: str = "",
    ) -> None:
        self.estimator = estimator
        self.weighting = weighting
        self.effective_beta = effective_beta
        self.model_name = model_name

    def fit(self, X: np.ndarray, y: np.ndarray):
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_fit_samples_ = int(y_arr.shape[0])
        classes, counts = np.unique(y_arr, return_counts=True)
        self.fit_class_counts_ = {int(c): int(cnt) for c, cnt in zip(classes, counts)}

        est = clone(self.estimator)
        if self.weighting == "unweighted":
            est.fit(X, y_arr)
        elif _supports_sample_weight(est):
            sw = compute_sample_weights(y_arr, strategy=self.weighting, beta=self.effective_beta)
            est.fit(X, y_arr, sample_weight=sw)
        elif _supports_class_weight(est):
            cw = compute_class_weights(y_arr, strategy=self.weighting, beta=self.effective_beta)
            est.set_params(class_weight=cw)
            est.fit(X, y_arr)
        else:
            raise ValueError(
                f"Model {self.model_name!r} ({type(est).__name__}) does not support "
                "cost-sensitive weighting."
            )
        self.estimator_ = est
        self.classes_ = est.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(X)


@dataclass(frozen=True)
class ImbalanceConfig:
    model_name: str = "logistic_regression"
    preprocess: str = "l2"
    pca_components: int | None = None
    weighting: str = "unweighted"
    effective_beta: float = 0.999
    sampler: str = "none"
    k_neighbors: int | None = None
    mixup_alpha: float = 0.4
    jitter_std: float = 0.05
    l2_normalize_synthetic: bool = True
    seed: int = 42


def build_imbalance_pipeline(
    config: ImbalanceConfig,
    *,
    y_train: np.ndarray | None = None,
    fold_seed: int | None = None,
) -> ImbPipeline:
    """Build an imblearn Pipeline executing features, optional sampler, and weighted classifier."""
    if config.weighting not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unknown weighting strategy {config.weighting!r}; "
            f"choose from {VALID_WEIGHTING_STRATEGIES}"
        )
    if config.weighting == "effective_number" and not (0.0 < float(config.effective_beta) < 1.0):
        raise ValueError(
            f"effective_number beta must lie strictly in (0, 1); got {config.effective_beta!r}"
        )
    if config.sampler not in VALID_SAMPLERS:
        raise ValueError(f"Unknown sampler {config.sampler!r}; choose from {VALID_SAMPLERS}")

    effective_seed = config.seed if fold_seed is None else fold_seed
    try:
        feature_pipeline = build_feature_pipeline(
            config.preprocess, config.pca_components, seed=effective_seed
        )
    except TypeError:
        feature_pipeline = build_feature_pipeline(config.preprocess, config.pca_components)
    sampler = build_sampler(
        config.sampler,
        seed=effective_seed,
        k_neighbors=config.k_neighbors,
        y_train=y_train,
        mixup_alpha=config.mixup_alpha,
        jitter_std=config.jitter_std,
        l2_normalize=config.l2_normalize_synthetic,
    )
    base_estimator = _build_classifier(config.model_name, seed=effective_seed)
    _validate_weighting_support(base_estimator, config.model_name, config.weighting)

    steps: list[tuple[str, Any]] = list(feature_pipeline.steps)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(
        (
            "classifier",
            _InFoldWeightedClassifier(
                estimator=base_estimator,
                weighting=config.weighting,
                effective_beta=config.effective_beta,
                model_name=config.model_name,
            ),
        )
    )
    return ImbPipeline(steps)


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


def run_imbalance_cv(
    x: np.ndarray,
    y: np.ndarray,
    config: ImbalanceConfig,
    auxiliary_datasets: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run strictly in-fold Stratified CV with zero validation-fold contamination."""
    x_arr = np.asarray(x, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    if x_arr.ndim != 2 or y_arr.ndim != 1 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("CV embeddings and labels must be aligned 2D/1D arrays")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2; got {n_splits}")
    validated_aux = _validate_auxiliary_datasets(auxiliary_datasets, x_arr.shape[1])

    probabilities = np.zeros((x_arr.shape[0], len(LABELS)), dtype=np.float64)
    fold_indices: list[list[int]] = []
    fold_summaries: list[dict[str, Any]] = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.seed)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(x_arr, y_arr)):
        x_train = x_arr[train_idx]
        y_train = y_arr[train_idx]
        x_val = x_arr[val_idx]
        y_val = y_arr[val_idx]

        if validated_aux:
            fit_x = np.vstack([x_train] + [aux_x for aux_x, _ in validated_aux])
            fit_y = np.concatenate([y_train] + [aux_y for _, aux_y in validated_aux])
        else:
            fit_x = x_train
            fit_y = y_train

        pipeline = build_imbalance_pipeline(
            config,
            y_train=fit_y,
            fold_seed=config.seed + fold_idx,
        )
        pipeline.fit(fit_x, fit_y)

        raw_probs = pipeline.predict_proba(x_val)
        classifier_step = pipeline.named_steps["classifier"]
        classes = classifier_step.classes_
        aligned = np.zeros((x_val.shape[0], len(LABELS)), dtype=np.float64)
        for local_index, class_id in enumerate(classes):
            aligned[:, int(class_id)] = raw_probs[:, local_index]

        row_sums = aligned.sum(axis=1, keepdims=True)
        if not np.all(np.isfinite(aligned)) or np.any(aligned < 0.0) or np.any(row_sums <= 0):
            raise RuntimeError("Model produced an invalid probability row")
        aligned /= row_sums
        probabilities[val_idx] = aligned

        val_classes, val_counts = np.unique(y_val, return_counts=True)
        fold_indices.append(val_idx.tolist())
        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_size_before": int(fit_y.shape[0]),
                "train_size_after": int(classifier_step.n_fit_samples_),
                "val_size": int(y_val.shape[0]),
                "val_class_counts": {int(c): int(cnt) for c, cnt in zip(val_classes, val_counts)},
            }
        )

    predictions = np.argmax(probabilities, axis=1).astype(np.int64)
    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "metrics": compute_metrics(y_arr, predictions),
        "fold_indices": fold_indices,
        "fold_summaries": fold_summaries,
        "config": asdict(config),
    }
