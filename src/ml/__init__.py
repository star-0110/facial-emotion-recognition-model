"""Leakage-free classical ML tooling for RAF-DB embeddings."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ArtifactBundle": ".artifacts",
    "ArtifactCompatibilityError": ".artifacts",
    "SCHEMA_VERSION": ".artifacts",
    "default_label_map": ".artifacts",
    "load_artifact": ".artifacts",
    "save_artifact": ".artifacts",
    "BaseModelSpec": ".ensembles",
    "OOFStackingEnsemble": ".ensembles",
    "SoftVotingEnsemble": ".ensembles",
    "default_diverse_base_specs": ".ensembles",
    "evaluate_ensemble_head_validation": ".ensembles",
    "fit_predict_oof": ".ensembles",
    "optimize_soft_voting_weights": ".ensembles",
    "run_ensemble_cv": ".ensembles",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
