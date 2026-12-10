from __future__ import annotations

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler


VALID_PREPROCESS = ("raw", "l2", "l2_std", "pca", "l2_pca", "svd", "l2_svd")
DIM_REDUCTION_PREPROCESS = ("pca", "l2_pca", "svd", "l2_svd")


def _resolve_n_components(
    preprocess: str,
    pca_components: int | None,
    n_components: int | None,
) -> int:
    if (
        pca_components is not None
        and n_components is not None
        and (
            type(pca_components) is not type(n_components)
            or pca_components != n_components
        )
    ):
        raise ValueError(
            "pca_components and n_components cannot both be specified with different values"
        )
    components = n_components if n_components is not None else pca_components
    if (
        components is None
        or isinstance(components, bool)
        or not isinstance(components, int)
        or components <= 0
    ):
        raise ValueError(
            f"pca_components / n_components must be a positive integer for {preprocess} preprocessing"
        )
    return components


def build_feature_pipeline(
    preprocess: str = "l2",
    pca_components: int | None = None,
    *,
    n_components: int | None = None,
    seed: int = 42,
) -> Pipeline:
    if preprocess not in VALID_PREPROCESS:
        raise ValueError(f"Unknown preprocess mode {preprocess!r}; choose from {VALID_PREPROCESS}")

    if preprocess == "raw":
        return Pipeline([("identity", FunctionTransformer())])

    if preprocess == "pca":
        components = _resolve_n_components(preprocess, pca_components, n_components)
        return Pipeline([("pca", PCA(n_components=components, svd_solver="full"))])

    if preprocess == "svd":
        components = _resolve_n_components(preprocess, pca_components, n_components)
        return Pipeline([("svd", TruncatedSVD(n_components=components, random_state=seed))])

    steps: list[tuple[str, object]] = [("l2", Normalizer(norm="l2"))]
    if preprocess in ("l2_std", "l2_pca"):
        steps.append(("scale", StandardScaler()))
    if preprocess == "l2_pca":
        components = _resolve_n_components(preprocess, pca_components, n_components)
        steps.append(("pca", PCA(n_components=components, svd_solver="full")))
    elif preprocess == "l2_svd":
        components = _resolve_n_components(preprocess, pca_components, n_components)
        steps.append(("svd", TruncatedSVD(n_components=components, random_state=seed)))
    return Pipeline(steps)
