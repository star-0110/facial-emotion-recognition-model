from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .data import CLASS_NAMES, VALID_MODES
from .evaluation import _align_and_validate_probabilities
from .postprocess import PostprocessPipeline


SCHEMA_VERSION = "1.0"
_REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "artifact_type",
    "model_name",
    "rafdb_mode",
    "embedding_dim",
    "preprocess",
    "pca_components",
    "base_models",
    "label_map",
    "postprocess",
    "cv_summary",
    "head_val_summary",
    "test_clean_summary",
    "seed",
    "artifact_filename",
    "artifact_sha256",
)


class ArtifactCompatibilityError(ValueError):
    """Raised when an ML artifact or manifest fails schema, checksum, or metadata validation."""


def default_label_map() -> dict[str, Any]:
    """Return canonical RAF-DB label map matching outputs/label_map.json."""
    names = list(CLASS_NAMES)
    return {
        "names": names,
        "label2id": {name: idx for idx, name in enumerate(names)},
        "id2label": {str(idx): name for idx, name in enumerate(names)},
    }


def validate_label_map(label_map: Any) -> dict[str, Any]:
    """Validate and normalize a label map dict matching outputs/label_map.json."""
    if not isinstance(label_map, Mapping):
        raise ArtifactCompatibilityError("label_map must be a JSON object with names/label2id/id2label")
    names = label_map.get("names")
    label2id = label_map.get("label2id")
    id2label = label_map.get("id2label")

    if (
        not isinstance(names, Sequence)
        or isinstance(names, (str, bytes))
        or len(names) < 2
        or not all(isinstance(name, str) and name for name in names)
    ):
        raise ArtifactCompatibilityError("label_map['names'] must be a list of non-empty strings")
    names_list = list(names)
    if len(set(names_list)) != len(names_list):
        raise ArtifactCompatibilityError("label_map['names'] must contain unique class names")

    if not isinstance(label2id, Mapping) or not isinstance(id2label, Mapping):
        raise ArtifactCompatibilityError("label_map must contain 'label2id' and 'id2label' mappings")

    expected_l2i = {name: idx for idx, name in enumerate(names_list)}
    expected_i2l = {str(idx): name for idx, name in enumerate(names_list)}

    norm_l2i: dict[str, int] = {}
    for k, v in label2id.items():
        if isinstance(v, bool) or not isinstance(v, int):
            raise ArtifactCompatibilityError(f"label2id[{k!r}] must be an integer")
        norm_l2i[str(k)] = int(v)
    norm_i2l = {str(k): str(v) for k, v in id2label.items()}

    if norm_l2i != expected_l2i:
        raise ArtifactCompatibilityError(
            "label_map['label2id'] is inconsistent with label_map['names']"
        )
    if norm_i2l != expected_i2l:
        raise ArtifactCompatibilityError(
            "label_map['id2label'] is inconsistent with label_map['names']"
        )
    return {"names": names_list, "label2id": expected_l2i, "id2label": expected_i2l}


def default_manifest_path(artifact_path: Path | str) -> Path:
    path = Path(artifact_path)
    if path.suffix == ".joblib":
        return path.with_suffix(".meta.json")
    return path.with_name(f"{path.name}.meta.json")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_postprocess_metadata(
    postprocess: PostprocessPipeline | None,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if postprocess is not None:
        raw = postprocess.to_dict()
        adjustment = raw.get("adjustment", {})
        bias_vec: list[float] | None = None
        if isinstance(adjustment, Mapping) and "bias_vector" in adjustment:
            bias_vec = [float(v) for v in adjustment["bias_vector"]]
        elif (
            isinstance(adjustment, Mapping)
            and adjustment.get("method") == "prior_adjustment"
            and postprocess.adjuster_ is not None
            and hasattr(postprocess.adjuster_, "_effective_bias")
            and postprocess.adjuster_.priors_ is not None
        ):
            bias_vec = [float(v) for v in postprocess.adjuster_._effective_bias()]
        return {
            **raw,
            "tuned_logit_bias": bias_vec,
        }
    if fallback is not None:
        out = dict(fallback)
        out.setdefault("method", "none")
        out.setdefault("tuned_logit_bias", None)
        return out
    return {
        "method": "none",
        "calibrator": {"method": "none"},
        "adjustment": {"method": "none"},
        "tuned_logit_bias": None,
    }


def _validate_core_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ArtifactCompatibilityError("Artifact metadata must be a mapping")
    meta = dict(metadata)

    schema_version = meta.get("schema_version", SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise ArtifactCompatibilityError(
            f"Unsupported artifact schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}"
        )
    meta["schema_version"] = SCHEMA_VERSION

    artifact_type = meta.get("artifact_type")
    if not isinstance(artifact_type, str) or not artifact_type.strip():
        raise ArtifactCompatibilityError("metadata['artifact_type'] must be a non-empty string")

    model_name = meta.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ArtifactCompatibilityError("metadata['model_name'] must be a non-empty string")

    rafdb_mode = meta.get("rafdb_mode")
    if rafdb_mode not in VALID_MODES:
        raise ArtifactCompatibilityError(
            f"metadata['rafdb_mode'] must be one of {VALID_MODES}; got {rafdb_mode!r}"
        )

    embedding_dim = meta.get("embedding_dim")
    if (
        isinstance(embedding_dim, bool)
        or not isinstance(embedding_dim, int)
        or embedding_dim <= 0
    ):
        raise ArtifactCompatibilityError(
            f"metadata['embedding_dim'] must be a positive integer; got {embedding_dim!r}"
        )

    preprocess = meta.get("preprocess")
    if not isinstance(preprocess, str) or not preprocess.strip():
        raise ArtifactCompatibilityError("metadata['preprocess'] must be a non-empty string")

    meta["label_map"] = validate_label_map(meta.get("label_map", default_label_map()))
    meta.setdefault("pca_components", None)
    meta.setdefault("base_models", [])
    meta.setdefault("cv_summary", None)
    meta.setdefault("head_val_summary", None)
    meta.setdefault("test_clean_summary", None)
    meta.setdefault("seed", 42)
    return meta


def _get_estimator_classes(estimator: Any) -> np.ndarray:
    if hasattr(estimator, "named_steps") and "classifier" in estimator.named_steps:
        return np.asarray(estimator.named_steps["classifier"].classes_)
    if hasattr(estimator, "classes_"):
        return np.asarray(estimator.classes_)
    raise ArtifactCompatibilityError(
        f"Loaded estimator {type(estimator).__name__} does not expose classes_"
    )


class ArtifactBundle:
    """Validated inference bundle holding fitted estimator, optional post-processor, and metadata."""

    def __init__(
        self,
        estimator: Any,
        metadata: Mapping[str, Any],
        *,
        postprocess: PostprocessPipeline | None = None,
    ) -> None:
        if estimator is None or not hasattr(estimator, "predict_proba"):
            raise ArtifactCompatibilityError(
                "ArtifactBundle estimator must expose predict_proba"
            )
        if postprocess is not None and not isinstance(postprocess, PostprocessPipeline):
            raise ArtifactCompatibilityError(
                "ArtifactBundle postprocess must be a PostprocessPipeline or None"
            )
        validated = _validate_core_metadata(metadata)
        validated["postprocess"] = _extract_postprocess_metadata(
            postprocess,
            fallback=validated.get("postprocess")
            if isinstance(validated.get("postprocess"), Mapping)
            else None,
        )
        self.estimator = estimator
        self.postprocess = postprocess
        self.metadata = validated

    @property
    def embedding_dim(self) -> int:
        return int(self.metadata["embedding_dim"])

    @property
    def label_map(self) -> dict[str, Any]:
        return self.metadata["label_map"]

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(self.metadata["label_map"]["names"])

    @property
    def rafdb_mode(self) -> str:
        return str(self.metadata["rafdb_mode"])

    @property
    def preprocess(self) -> str:
        return str(self.metadata["preprocess"])

    @property
    def model_name(self) -> str:
        return str(self.metadata["model_name"])

    @property
    def artifact_type(self) -> str:
        return str(self.metadata["artifact_type"])

    def _raw_predict_proba(self, X: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(X, dtype=np.float32)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0:
            raise ArtifactCompatibilityError(
                f"Input embeddings must be a non-empty 2D array; got shape {x_arr.shape}"
            )
        if x_arr.shape[1] != self.embedding_dim:
            raise ArtifactCompatibilityError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, got {x_arr.shape[1]}"
            )
        if not np.all(np.isfinite(x_arr)):
            raise ArtifactCompatibilityError("Input embeddings contain NaN or infinite values")

        raw_probs = self.estimator.predict_proba(x_arr)
        classes = _get_estimator_classes(self.estimator)
        return _align_and_validate_probabilities(
            raw_probs, classes, n_classes=len(self.class_names)
        )

    def predict_proba(
        self,
        X: np.ndarray,
        *,
        apply_postprocess: bool = True,
    ) -> np.ndarray:
        probs = self._raw_predict_proba(X)
        if apply_postprocess and self.postprocess is not None:
            probs = self.postprocess.transform_proba(probs)
        return probs

    def predict(
        self,
        X: np.ndarray,
        *,
        apply_postprocess: bool = True,
    ) -> np.ndarray:
        probs = self._raw_predict_proba(X)
        if apply_postprocess and self.postprocess is not None:
            return self.postprocess.predict(probs)
        return np.argmax(probs, axis=1).astype(np.int64)


def save_artifact(
    bundle: ArtifactBundle,
    artifact_path: Path | str,
    manifest_path: Path | str | None = None,
    *,
    compress: tuple[str, int] | int = ("gzip", 3),
) -> tuple[Path, Path]:
    """Serialize an ArtifactBundle to compressed .joblib plus validated sibling JSON manifest."""
    if not isinstance(bundle, ArtifactBundle):
        raise TypeError(f"Expected ArtifactBundle; got {type(bundle).__name__}")

    art_path = Path(artifact_path)
    man_path = Path(manifest_path) if manifest_path is not None else default_manifest_path(art_path)
    art_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    embedded_metadata = dict(bundle.metadata)
    embedded_metadata["postprocess"] = _extract_postprocess_metadata(
        bundle.postprocess,
        fallback=embedded_metadata.get("postprocess")
        if isinstance(embedded_metadata.get("postprocess"), Mapping)
        else None,
    )
    embedded_metadata["artifact_filename"] = art_path.name

    payload = {
        "schema_version": SCHEMA_VERSION,
        "estimator": bundle.estimator,
        "postprocess": bundle.postprocess,
        "metadata": embedded_metadata,
    }
    joblib.dump(payload, art_path, compress=compress)

    sha256 = _sha256_file(art_path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": embedded_metadata["artifact_type"],
        "model_name": embedded_metadata["model_name"],
        "rafdb_mode": embedded_metadata["rafdb_mode"],
        "embedding_dim": embedded_metadata["embedding_dim"],
        "preprocess": embedded_metadata["preprocess"],
        "pca_components": embedded_metadata["pca_components"],
        "base_models": embedded_metadata["base_models"],
        "label_map": embedded_metadata["label_map"],
        "postprocess": embedded_metadata["postprocess"],
        "cv_summary": embedded_metadata["cv_summary"],
        "head_val_summary": embedded_metadata["head_val_summary"],
        "test_clean_summary": embedded_metadata["test_clean_summary"],
        "seed": embedded_metadata["seed"],
        "artifact_filename": art_path.name,
        "artifact_sha256": sha256,
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return art_path, man_path


def _check_compatibility(
    manifest: Mapping[str, Any],
    *,
    expected_label_map: Mapping[str, Any] | None,
    expected_preprocess: str | None,
    expected_mode: str | None,
    expected_embedding_dim: int | None,
) -> None:
    if expected_label_map is not None:
        exp_lm = validate_label_map(expected_label_map)
        if manifest["label_map"] != exp_lm:
            raise ArtifactCompatibilityError(
                f"Label map mismatch: artifact has {manifest['label_map']['names']}, "
                f"expected {exp_lm['names']}"
            )
    if expected_preprocess is not None and manifest["preprocess"] != expected_preprocess:
        raise ArtifactCompatibilityError(
            f"Preprocess mismatch: artifact has {manifest['preprocess']!r}, "
            f"expected {expected_preprocess!r}"
        )
    if expected_mode is not None and manifest["rafdb_mode"] != expected_mode:
        raise ArtifactCompatibilityError(
            f"RAF-DB mode mismatch: artifact has {manifest['rafdb_mode']!r}, "
            f"expected {expected_mode!r}"
        )
    if expected_embedding_dim is not None and manifest["embedding_dim"] != expected_embedding_dim:
        raise ArtifactCompatibilityError(
            f"Embedding dimension mismatch: artifact has {manifest['embedding_dim']}, "
            f"expected {expected_embedding_dim}"
        )


def load_artifact(
    artifact_path: Path | str,
    manifest_path: Path | str | None = None,
    *,
    expected_label_map: Mapping[str, Any] | None = None,
    expected_preprocess: str | None = None,
    expected_mode: str | None = None,
    expected_embedding_dim: int | None = None,
    verify_checksum: bool = True,
) -> ArtifactBundle:
    """Load and validate an ML artifact and its sibling metadata manifest."""
    art_path = Path(artifact_path)
    man_path = Path(manifest_path) if manifest_path is not None else default_manifest_path(art_path)

    if not art_path.is_file():
        raise ArtifactCompatibilityError(f"Artifact file not found: {art_path}")
    if not man_path.is_file():
        raise ArtifactCompatibilityError(f"Artifact manifest file not found: {man_path}")

    try:
        raw_manifest = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactCompatibilityError(f"Failed to parse manifest JSON at {man_path}: {exc}") from exc

    if not isinstance(raw_manifest, dict):
        raise ArtifactCompatibilityError("Artifact manifest must be a JSON object")

    missing_keys = [k for k in _REQUIRED_MANIFEST_KEYS if k not in raw_manifest]
    if missing_keys:
        raise ArtifactCompatibilityError(
            f"Artifact manifest is missing required key(s): {missing_keys}"
        )

    manifest = _validate_core_metadata(raw_manifest)

    if verify_checksum:
        expected_sha = manifest.get("artifact_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ArtifactCompatibilityError("Manifest artifact_sha256 is missing or malformed")
        actual_sha = _sha256_file(art_path)
        if actual_sha != expected_sha:
            raise ArtifactCompatibilityError(
                f"Artifact SHA-256 checksum mismatch: manifest has {expected_sha}, "
                f"actual file is {actual_sha}"
            )

    _check_compatibility(
        manifest,
        expected_label_map=expected_label_map,
        expected_preprocess=expected_preprocess,
        expected_mode=expected_mode,
        expected_embedding_dim=expected_embedding_dim,
    )

    try:
        payload = joblib.load(art_path)
    except Exception as exc:
        raise ArtifactCompatibilityError(f"Failed to load joblib artifact at {art_path}: {exc}") from exc

    if not isinstance(payload, Mapping) or "estimator" not in payload or "metadata" not in payload:
        raise ArtifactCompatibilityError("Serialized artifact payload is malformed")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactCompatibilityError(
            f"Serialized payload schema_version {payload.get('schema_version')!r} "
            f"does not match {SCHEMA_VERSION!r}"
        )

    embedded = _validate_core_metadata(payload["metadata"])
    for key in (
        "artifact_type",
        "model_name",
        "rafdb_mode",
        "embedding_dim",
        "preprocess",
        "label_map",
    ):
        if embedded[key] != manifest[key]:
            raise ArtifactCompatibilityError(
                f"Manifest/payload mismatch for {key!r}: manifest={manifest[key]!r}, "
                f"payload={embedded[key]!r}"
            )

    return ArtifactBundle(
        estimator=payload["estimator"],
        postprocess=payload.get("postprocess"),
        metadata=manifest,
    )
