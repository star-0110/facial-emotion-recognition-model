from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler


VALID_PREPROCESS = ("l2", "l2_std", "l2_pca")


def build_feature_pipeline(preprocess: str = "l2", pca_components: int | None = None) -> Pipeline:
    if preprocess not in VALID_PREPROCESS:
        raise ValueError(f"Unknown preprocess mode {preprocess!r}; choose from {VALID_PREPROCESS}")

    steps = [("l2", Normalizer(norm="l2"))]
    if preprocess in ("l2_std", "l2_pca"):
        steps.append(("scale", StandardScaler()))
    if preprocess == "l2_pca":
        if pca_components is None or pca_components <= 0:
            raise ValueError("pca_components must be a positive integer for l2_pca preprocessing")
        steps.append(("pca", PCA(n_components=pca_components, svd_solver="full")))
    return Pipeline(steps)
