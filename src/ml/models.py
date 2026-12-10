from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression


VALID_MODELS = ("logistic_regression", "shrinkage_lda")


def build_baseline_model(name: str, seed: int = 42):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=seed,
        )
    if name == "shrinkage_lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(f"Unknown baseline model {name!r}; choose from {VALID_MODELS}")
