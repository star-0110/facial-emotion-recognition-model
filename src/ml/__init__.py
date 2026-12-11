"""Leakage-free classical ML tooling for RAF-DB embeddings."""

from .artifacts import (
    SCHEMA_VERSION,
    ArtifactBundle,
    ArtifactCompatibilityError,
    default_label_map,
    load_artifact,
    save_artifact,
)
from .ensembles import (
    BaseModelSpec,
    OOFStackingEnsemble,
    SoftVotingEnsemble,
    default_diverse_base_specs,
    evaluate_ensemble_head_validation,
    fit_predict_oof,
    optimize_soft_voting_weights,
    run_ensemble_cv,
)

__all__ = [
    "ArtifactBundle",
    "ArtifactCompatibilityError",
    "BaseModelSpec",
    "OOFStackingEnsemble",
    "SCHEMA_VERSION",
    "SoftVotingEnsemble",
    "default_diverse_base_specs",
    "default_label_map",
    "evaluate_ensemble_head_validation",
    "fit_predict_oof",
    "load_artifact",
    "optimize_soft_voting_weights",
    "run_ensemble_cv",
    "save_artifact",
]
