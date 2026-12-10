from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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

from .evaluation import (
    LABELS,
    _align_and_validate_probabilities,
    _stack_with_auxiliary,
    _validate_auxiliary_datasets,
    compute_metrics,
)
from .features import build_feature_pipeline
from .models import ALL_MODELS, build_model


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


class _BaseEmbeddingSampler(BaseOverSampler):
    """Shared resampling loop and optional L2 re-projection for embedding oversamplers."""

    _parameter_constraints: dict = {
        **BaseOverSampler._parameter_constraints,
        "l2_normalize": ["boolean"],
    }

    def __init__(
        self,
        *,
        sampling_strategy="auto",
        l2_normalize: bool = True,
        random_state=None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.l2_normalize = l2_normalize
        self.random_state = random_state

    def _generate_class_samples(
        self,
        class_x: np.ndarray,
        n_to_gen: int,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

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
            synthetic, fallback = self._generate_class_samples(class_x, n_to_gen, rng)
            if self.l2_normalize:
                synthetic = _safe_l2_normalize(synthetic, fallback=fallback)
            synth_x_parts.append(synthetic.astype(x_arr.dtype, copy=False))
            synth_y_parts.append(np.full(n_to_gen, class_label, dtype=y_arr.dtype))

        if not synth_x_parts:
            return x_arr.copy(), y_arr.copy()
        return (
            np.vstack([x_arr, *synth_x_parts]),
            np.concatenate([y_arr, *synth_y_parts]),
        )


class EmbeddingMixupSampler(_BaseEmbeddingSampler):
    """Intra-class convex-combination oversampler in embedding space.

    Generates synthetic embeddings ``lam * x_i + (1 - lam) * x_j`` with
    ``lam ~ Beta(alpha, alpha)`` strictly within each minority class and
    optionally re-projects onto the unit hypersphere.
    """

    _parameter_constraints: dict = {
        **_BaseEmbeddingSampler._parameter_constraints,
        "alpha": [Interval(Real, 0.0, None, closed="neither")],
    }

    def __init__(
        self,
        *,
        sampling_strategy="auto",
        alpha: float = 0.4,
        l2_normalize: bool = True,
        random_state=None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            l2_normalize=l2_normalize,
            random_state=random_state,
        )
        self.alpha = alpha

    def _generate_class_samples(
        self,
        class_x: np.ndarray,
        n_to_gen: int,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_class = class_x.shape[0]
        idx_a = rng.randint(0, n_class, size=n_to_gen)
        if n_class >= 2:
            offsets = rng.randint(1, n_class, size=n_to_gen)
            idx_b = (idx_a + offsets) % n_class
        else:
            idx_b = idx_a
        lam = rng.beta(self.alpha, self.alpha, size=(n_to_gen, 1))
        mixed = lam * class_x[idx_a] + (1.0 - lam) * class_x[idx_b]
        return mixed, class_x[idx_a]


class EmbeddingJitterSampler(_BaseEmbeddingSampler):
    """Minority-class replication plus isotropic Gaussian jitter in embedding space."""

    _parameter_constraints: dict = {
        **_BaseEmbeddingSampler._parameter_constraints,
        "noise_std": [Interval(Real, 0.0, None, closed="left")],
    }

    def __init__(
        self,
        *,
        sampling_strategy="auto",
        noise_std: float = 0.05,
        l2_normalize: bool = True,
        random_state=None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            l2_normalize=l2_normalize,
            random_state=random_state,
        )
        self.noise_std = noise_std

    def _generate_class_samples(
        self,
        class_x: np.ndarray,
        n_to_gen: int,
        rng: np.random.RandomState,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.randint(0, class_x.shape[0], size=n_to_gen)
        base = class_x[idx]
        if self.noise_std > 0.0:
            noise = rng.normal(loc=0.0, scale=self.noise_std, size=base.shape)
            jittered = base + noise
        else:
            jittered = base.copy()
        return jittered, base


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


@dataclass(frozen=True)
class _SamplerBuildContext:
    name: str
    seed: int
    k_neighbors: int | None
    y_train: np.ndarray | None
    mixup_alpha: float
    jitter_std: float
    l2_normalize: bool


def _build_smote(ctx: _SamplerBuildContext) -> SMOTE:
    eff_k = _resolve_oversample_k(ctx.name, ctx.k_neighbors, default_k=5, y_train=ctx.y_train)
    return SMOTE(random_state=ctx.seed, k_neighbors=eff_k)


def _build_borderline_smote(ctx: _SamplerBuildContext) -> BorderlineSMOTE:
    eff_k = _resolve_oversample_k(ctx.name, ctx.k_neighbors, default_k=5, y_train=ctx.y_train)
    m_neighbors = 10
    if ctx.y_train is not None:
        m_neighbors = min(10, max(1, int(np.asarray(ctx.y_train).size) - 1))
    return BorderlineSMOTE(
        random_state=ctx.seed,
        k_neighbors=eff_k,
        m_neighbors=m_neighbors,
    )


def _build_adasyn(ctx: _SamplerBuildContext) -> ADASYN:
    eff_k = _resolve_oversample_k(ctx.name, ctx.k_neighbors, default_k=5, y_train=ctx.y_train)
    return ADASYN(random_state=ctx.seed, n_neighbors=eff_k)


def _build_enn(ctx: _SamplerBuildContext) -> EditedNearestNeighbours:
    eff_k = _resolve_enn_k(ctx.k_neighbors, default_k=3, y_train=ctx.y_train)
    return EditedNearestNeighbours(n_neighbors=eff_k)


def _build_smote_tomek(ctx: _SamplerBuildContext) -> SMOTETomek:
    eff_k = _resolve_oversample_k(ctx.name, ctx.k_neighbors, default_k=5, y_train=ctx.y_train)
    return SMOTETomek(
        random_state=ctx.seed,
        smote=SMOTE(random_state=ctx.seed, k_neighbors=eff_k),
        tomek=TomekLinks(),
    )


def _build_smote_enn(ctx: _SamplerBuildContext) -> SMOTEENN:
    eff_k = _resolve_oversample_k(ctx.name, ctx.k_neighbors, default_k=5, y_train=ctx.y_train)
    eff_enn_k = _resolve_enn_k(None, default_k=3, y_train=ctx.y_train)
    return SMOTEENN(
        random_state=ctx.seed,
        smote=SMOTE(random_state=ctx.seed, k_neighbors=eff_k),
        enn=EditedNearestNeighbours(n_neighbors=eff_enn_k),
    )


_SAMPLER_BUILDERS: dict[str, Callable[[_SamplerBuildContext], BaseSampler | None]] = {
    "none": lambda ctx: None,
    "random_oversampler": lambda ctx: RandomOverSampler(random_state=ctx.seed),
    "smote": _build_smote,
    "borderline_smote": _build_borderline_smote,
    "adasyn": _build_adasyn,
    "embedding_mixup": lambda ctx: EmbeddingMixupSampler(
        alpha=ctx.mixup_alpha,
        l2_normalize=ctx.l2_normalize,
        random_state=ctx.seed,
    ),
    "embedding_jitter": lambda ctx: EmbeddingJitterSampler(
        noise_std=ctx.jitter_std,
        l2_normalize=ctx.l2_normalize,
        random_state=ctx.seed,
    ),
    "random_undersampler": lambda ctx: RandomUnderSampler(random_state=ctx.seed),
    "tomek_links": lambda ctx: TomekLinks(),
    "enn": _build_enn,
    "smote_tomek": _build_smote_tomek,
    "smote_enn": _build_smote_enn,
}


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
    builder = _SAMPLER_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown sampler {name!r}; choose from {VALID_SAMPLERS}")
    return builder(
        _SamplerBuildContext(
            name=name,
            seed=seed,
            k_neighbors=k_neighbors,
            y_train=y_train,
            mixup_alpha=mixup_alpha,
            jitter_std=jitter_std,
            l2_normalize=l2_normalize,
        )
    )


def get_available_models() -> tuple[str, ...]:
    """Return all registered model names."""
    return ALL_MODELS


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
    """Internal classifier adapter applying fold-local cost-sensitive weights."""

    def __init__(
        self,
        estimator: Any,
        weighting: str = "unweighted",
        effective_beta: float = 0.999,
        model_name: str = "",
        class_weight_map: Mapping[int, float] | None = None,
    ) -> None:
        self.estimator = estimator
        self.weighting = weighting
        self.effective_beta = effective_beta
        self.model_name = model_name
        self.class_weight_map = class_weight_map

    def fit(self, X: np.ndarray, y: np.ndarray):
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_fit_samples_ = int(y_arr.shape[0])
        classes, counts = np.unique(y_arr, return_counts=True)
        self.fit_class_counts_ = {int(c): int(cnt) for c, cnt in zip(classes, counts)}

        est = clone(self.estimator)
        if self.weighting == "unweighted":
            self.applied_class_weights_ = {int(c): 1.0 for c in classes}
            self.applied_sample_weights_: np.ndarray | None = None
            est.fit(X, y_arr)
        else:
            if self.class_weight_map is not None:
                cw_lookup = {int(k): float(v) for k, v in self.class_weight_map.items()}
                missing = [int(c) for c in classes if int(c) not in cw_lookup]
                if missing:
                    raise ValueError(
                        f"Pre-computed class_weight_map is missing class labels {missing}"
                    )
                cw_present = {int(c): cw_lookup[int(c)] for c in classes}
            else:
                cw_present = compute_class_weights(
                    y_arr, strategy=self.weighting, beta=self.effective_beta
                )
            self.applied_class_weights_ = cw_present

            if _supports_sample_weight(est):
                sw = np.array([cw_present[int(label)] for label in y_arr], dtype=np.float64)
                self.applied_sample_weights_ = sw
                est.fit(X, y_arr, sample_weight=sw)
            elif _supports_class_weight(est):
                self.applied_sample_weights_ = None
                est.set_params(class_weight=cw_present)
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
    l2_normalize_synthetic: bool | None = None
    sampler_params: Mapping[str, Any] | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.sampler_params is not None:
            if not isinstance(self.sampler_params, Mapping):
                raise TypeError("sampler_params must be a mapping or None")
            object.__setattr__(self, "sampler_params", dict(self.sampler_params))


def _resolve_synthetic_l2_normalize(
    config: ImbalanceConfig,
    merged_sampler_params: Mapping[str, Any],
) -> bool:
    if "l2_normalize" in merged_sampler_params:
        return bool(merged_sampler_params["l2_normalize"])
    if config.l2_normalize_synthetic is not None:
        return bool(config.l2_normalize_synthetic)
    return config.preprocess == "l2"


def build_imbalance_pipeline(
    config: ImbalanceConfig,
    *,
    y_train: np.ndarray | None = None,
    fold_seed: int | None = None,
    sampler_params: Mapping[str, Any] | None = None,
    class_weight_map: Mapping[int, float] | None = None,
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

    merged_sampler_params: dict[str, Any] = {}
    if config.sampler_params is not None:
        merged_sampler_params.update(config.sampler_params)
    if sampler_params is not None:
        if not isinstance(sampler_params, Mapping):
            raise TypeError("sampler_params must be a mapping or None")
        merged_sampler_params.update(sampler_params)

    effective_seed = config.seed if fold_seed is None else fold_seed
    feature_pipeline = build_feature_pipeline(
        config.preprocess, config.pca_components, seed=effective_seed
    )
    l2_normalize = _resolve_synthetic_l2_normalize(config, merged_sampler_params)
    sampler = build_sampler(
        config.sampler,
        seed=effective_seed,
        k_neighbors=merged_sampler_params.get("k_neighbors", config.k_neighbors),
        y_train=y_train,
        mixup_alpha=merged_sampler_params.get(
            "alpha", merged_sampler_params.get("mixup_alpha", config.mixup_alpha)
        ),
        jitter_std=merged_sampler_params.get(
            "noise_std", merged_sampler_params.get("jitter_std", config.jitter_std)
        ),
        l2_normalize=l2_normalize,
    )
    base_estimator = build_model(config.model_name, seed=effective_seed)
    _validate_weighting_support(base_estimator, config.model_name, config.weighting)

    resolved_class_weights: dict[int, float] | None = None
    if config.weighting != "unweighted":
        if class_weight_map is not None:
            resolved_class_weights = {int(k): float(v) for k, v in class_weight_map.items()}
        elif y_train is not None:
            resolved_class_weights = compute_class_weights(
                y_train, strategy=config.weighting, beta=config.effective_beta
            )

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
                class_weight_map=resolved_class_weights,
            ),
        )
    )
    return ImbPipeline(steps)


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

        fit_x, fit_y = _stack_with_auxiliary(x_train, y_train, validated_aux)
        fold_class_weights = (
            compute_class_weights(
                fit_y, strategy=config.weighting, beta=config.effective_beta
            )
            if config.weighting != "unweighted"
            else None
        )

        pipeline = build_imbalance_pipeline(
            config,
            y_train=fit_y,
            fold_seed=config.seed + fold_idx,
            class_weight_map=fold_class_weights,
        )
        pipeline.fit(fit_x, fit_y)

        raw_probs = pipeline.predict_proba(x_val)
        classifier_step = pipeline.named_steps["classifier"]
        probabilities[val_idx] = _align_and_validate_probabilities(
            raw_probs, classifier_step.classes_
        )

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
