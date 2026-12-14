from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.preprocessing import Normalizer
import torch
import torch.nn.functional as F
import yaml

from src.data.preprocess import crop_to_tensor, detect_faces_with_eyes
from src.model_loader import load_backbone, load_fer_models, load_head

from .artifacts import (
    ArtifactBundle,
    ArtifactCompatibilityError,
    default_label_map,
    default_manifest_path,
    load_artifact,
    validate_label_map,
)
from .ensembles import OOFStackingEnsemble, SoftVotingEnsemble
from .features import VALID_PREPROCESS
from .postprocess import apply_logit_bias


VALID_ARTIFACT_PREPROCESS = frozenset((*VALID_PREPROCESS, "heterogeneous"))


def _module_device(module: torch.nn.Module, fallback: torch.device | None = None) -> torch.device:
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return fallback if fallback is not None else torch.device("cpu")


def _validate_unit_weight(ml_weight: Any) -> float:
    if isinstance(ml_weight, (bool, np.bool_)) or not isinstance(
        ml_weight, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"ml_weight must be a finite float in [0.0, 1.0]; got {ml_weight!r}"
        )
    weight = float(ml_weight)
    if not np.isfinite(weight) or weight < 0.0 or weight > 1.0:
        raise ValueError(f"ml_weight must lie in [0.0, 1.0]; got {ml_weight!r}")
    return weight


def _validate_and_normalize_probs(probs: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            f"{name} must be a non-empty 2D array (N, C>=2); got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative values")
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"{name} contains a zero-sum row")
    return arr / row_sums


def blend_probabilities(
    ml_probs: np.ndarray,
    dl_probs: np.ndarray,
    *,
    ml_weight: float = 0.5,
) -> np.ndarray:
    """Weighted convex combination of classical ML and DL probability distributions."""
    weight = _validate_unit_weight(ml_weight)
    ml_norm = _validate_and_normalize_probs(ml_probs, name="ml_probs")
    dl_norm = _validate_and_normalize_probs(dl_probs, name="dl_probs")
    if ml_norm.shape != dl_norm.shape:
        raise ValueError(
            f"ml_probs shape {ml_norm.shape} does not match dl_probs shape {dl_norm.shape}"
        )
    if weight == 1.0:
        return ml_norm.copy()
    if weight == 0.0:
        return dl_norm.copy()
    blended = weight * ml_norm + (1.0 - weight) * dl_norm
    return blended / blended.sum(axis=1, keepdims=True)


def parse_logit_bias(
    bias: Sequence[float] | np.ndarray | Mapping[str, float] | None,
    class_names: Sequence[str],
) -> np.ndarray | None:
    """Parse an optional per-class logit bias mapping or vector aligned to class_names."""
    if bias is None:
        return None
    names = list(class_names)
    if isinstance(bias, Mapping):
        unknown = [k for k in bias if k not in names]
        if unknown:
            raise ValueError(
                f"Unknown class name(s) in logit bias: {unknown}; expected subset of {names}"
            )
        vec = np.zeros(len(names), dtype=np.float64)
        for idx, name in enumerate(names):
            if name not in bias:
                continue
            val = bias[name]
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"Logit bias for {name!r} must be a finite number; got {val!r}")
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"Logit bias for {name!r} must be finite; got {val!r}")
            vec[idx] = fval
        return vec

    if isinstance(bias, (str, bytes)):
        raise ValueError("Logit bias must be a mapping or numeric sequence, not a string")
    raw_seq = list(bias)
    if len(raw_seq) != len(names):
        raise ValueError(
            f"Logit bias vector length ({len(raw_seq)}) must match number of classes ({len(names)})"
        )
    for idx, val in enumerate(raw_seq):
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"Logit bias entry #{idx} must be a finite number; got {val!r}")
    vec = np.asarray(raw_seq, dtype=np.float64)
    if vec.ndim != 1 or not np.all(np.isfinite(vec)):
        raise ValueError("Logit bias vector must be a 1D sequence of finite numbers")
    return vec


def extract_embeddings_batch(
    backbone: torch.nn.Module,
    batch: torch.Tensor,
    *,
    l2_norm: bool = False,
) -> np.ndarray:
    """Run backbone forward pass under inference_mode (+ CUDA fp16 autocast) and return float32 embeddings."""
    if not isinstance(batch, torch.Tensor):
        raise TypeError(f"batch must be a torch.Tensor; got {type(batch).__name__}")
    if batch.ndim < 2 or batch.shape[0] == 0:
        raise ValueError(
            f"batch must be non-empty with batch dimension first; got shape {tuple(batch.shape)}"
        )

    device = _module_device(backbone, fallback=batch.device)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            emb = backbone(batch.to(device))
        emb = emb.float()
        if l2_norm:
            emb = F.normalize(emb, dim=1)
        out = emb.detach().cpu().numpy().astype(np.float32, copy=False)

    if out.ndim != 2 or out.shape[0] != batch.shape[0]:
        raise ValueError(
            f"Backbone must return 2D embeddings (N, D) matching batch size {batch.shape[0]}; "
            f"got shape {out.shape}"
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("Backbone produced NaN or infinite embeddings")
    return out


def forward_dl_probs_from_embeddings(
    embeddings: np.ndarray,
    dl_head: torch.nn.Module,
    *,
    l2_norm: bool = True,
    logit_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Forward raw DINOv3 embeddings through a PyTorch DL head matching src/model_loader.py parity."""
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    if emb_arr.ndim != 2 or emb_arr.shape[0] == 0:
        raise ValueError(f"embeddings must be a non-empty 2D array; got shape {emb_arr.shape}")
    if not np.all(np.isfinite(emb_arr)):
        raise ValueError("embeddings contain NaN or infinite values")

    device = _module_device(dl_head)
    with torch.inference_mode():
        emb_t = torch.from_numpy(emb_arr).to(device=device, dtype=torch.float32)
        if l2_norm:
            emb_t = F.normalize(emb_t, dim=1)
        logits = dl_head(emb_t).float().cpu().numpy()

    if logits.ndim != 2 or logits.shape[0] != emb_arr.shape[0]:
        raise ValueError(
            f"DL head must return 2D logits matching batch size {emb_arr.shape[0]}; got {logits.shape}"
        )
    if logit_bias is not None:
        bias_arr = np.asarray(logit_bias, dtype=np.float32)
        if bias_arr.ndim != 1 or bias_arr.shape[0] != logits.shape[1]:
            raise ValueError(
                f"dl_logit_bias shape {bias_arr.shape} does not match DL head outputs ({logits.shape[1]},)"
            )
        if not np.all(np.isfinite(bias_arr)):
            raise ValueError("dl_logit_bias must contain finite values")
        logits = logits + bias_arr[None, :]
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return _validate_and_normalize_probs(probs, name="dl_probs")


def prepare_face_tensors(
    pil_img: Image.Image,
    detections: Sequence[
        tuple[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray] | None]
    ]
    | None,
    post_transform: Any,
    *,
    crop_margin: float = 0.15,
    crop_fraction: float = 0.7593,
) -> tuple[list[tuple[int, int, int, int]], torch.Tensor]:
    """Prepare face tensor batch via src.data.preprocess.crop_to_tensor identically to PR #1 scripts."""
    rgb_img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    if detections:
        boxes = [
            (int(box[0]), int(box[1]), int(box[2]), int(box[3])) for box, _ in detections
        ]
        tensors = [
            crop_to_tensor(
                rgb_img,
                box,
                post_transform,
                crop_margin=crop_margin,
                crop_fraction=crop_fraction,
                eyes=eyes,
            )
            for box, eyes in detections
        ]
        return boxes, torch.stack(tensors)

    fallback_tensor = crop_to_tensor(
        rgb_img,
        None,
        post_transform,
        crop_margin=crop_margin,
        crop_fraction=crop_fraction,
        eyes=None,
    )
    return [], torch.stack([fallback_tensor])


def _estimator_handles_l2_internally(estimator: Any) -> bool:
    """Return True if an estimator/pipeline/ensemble already applies L2 normalization internally."""
    if isinstance(estimator, Normalizer) and getattr(estimator, "norm", None) == "l2":
        return True
    if hasattr(estimator, "named_steps") and isinstance(estimator.named_steps, Mapping):
        return any(
            _estimator_handles_l2_internally(step) for step in estimator.named_steps.values()
        )
    if isinstance(estimator, (SoftVotingEnsemble, OOFStackingEnsemble)):
        # SoftVotingEnsemble / OOFStackingEnsemble own per-base-model ImbPipelines.
        return True
    return False


def _resolve_input_l2_norm(
    bundle: ArtifactBundle,
    l2_normalize_inputs: bool | None,
) -> bool:
    """Validate manifest preprocess contract and decide whether external L2 normalization is required.

    Training pipelines built by ``src/ml/features.py`` and ``src/ml/ensembles.py`` ingest raw
    (non-L2-normalized) DINOv3 embeddings and apply ``Normalizer(norm='l2')`` internally when
    configured for L2 preprocessing. External L2 normalization is therefore disabled whenever
    the estimator already contains an internal L2 step or uses ``raw``/``pca``/``svd``/
    ``heterogeneous`` preprocessing, preventing double-normalization or scale corruption.
    Bare standalone estimators without an internal pipeline and with ``preprocess='l2'`` receive
    explicit L2 normalization to match training.
    """
    preprocess = bundle.preprocess
    if preprocess not in VALID_ARTIFACT_PREPROCESS:
        raise ArtifactCompatibilityError(
            f"Unsupported artifact preprocess mode {preprocess!r}; "
            f"expected one of {sorted(VALID_ARTIFACT_PREPROCESS)}"
        )

    handles_l2 = _estimator_handles_l2_internally(bundle.estimator)
    if l2_normalize_inputs is True:
        if preprocess in ("raw", "pca", "svd", "heterogeneous"):
            raise ArtifactCompatibilityError(
                f"Cannot apply external L2 normalization to an artifact with preprocess={preprocess!r}"
            )
        if handles_l2:
            raise ArtifactCompatibilityError(
                "Artifact estimator already applies L2 normalization internally; "
                "l2_normalize_inputs=True would double-normalize input embeddings"
            )
        return True

    if l2_normalize_inputs is False:
        return False

    # Automatic manifest-validated mode
    if preprocess in ("raw", "pca", "svd", "heterogeneous"):
        return False
    if handles_l2:
        return False
    if preprocess == "l2":
        return True
    raise ArtifactCompatibilityError(
        f"Artifact declares preprocess={preprocess!r} without an internal preprocessing pipeline; "
        "re-export a full pipeline artifact with scripts/ml_train.py"
    )


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (x / safe_norms).astype(np.float32, copy=False)


class ClassicalFERPredictor:
    """Inference wrapper around a validated classical ML ArtifactBundle with optional ML+DL blending."""

    def __init__(
        self,
        bundle: ArtifactBundle,
        *,
        l2_normalize_inputs: bool | None = None,
        artifact_path: Path | None = None,
    ) -> None:
        if not isinstance(bundle, ArtifactBundle):
            raise TypeError(f"Expected ArtifactBundle; got {type(bundle).__name__}")
        self.bundle = bundle
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None
        self.apply_input_l2_norm = _resolve_input_l2_norm(bundle, l2_normalize_inputs)

    @classmethod
    def from_artifact(
        cls,
        artifact_path: Path | str,
        manifest_path: Path | str | None = None,
        *,
        expected_label_map: Mapping[str, Any] | None = None,
        expected_preprocess: str | None = None,
        expected_mode: str | None = None,
        expected_embedding_dim: int | None = None,
        verify_checksum: bool = True,
        l2_normalize_inputs: bool | None = None,
    ) -> ClassicalFERPredictor:
        art_path = Path(artifact_path)
        man_path = (
            Path(manifest_path) if manifest_path is not None else default_manifest_path(art_path)
        )
        if not art_path.is_file():
            raise FileNotFoundError(
                f"Classical ML artifact not found: {art_path}. "
                "Train and export it first with: python scripts/ml_train.py"
            )
        if not man_path.is_file():
            raise FileNotFoundError(
                f"Classical ML artifact manifest not found: {man_path} "
                f"(expected sibling manifest for {art_path}). "
                "Regenerate both files with: python scripts/ml_train.py"
            )
        bundle = load_artifact(
            art_path,
            manifest_path=man_path,
            expected_label_map=expected_label_map,
            expected_preprocess=expected_preprocess,
            expected_mode=expected_mode,
            expected_embedding_dim=expected_embedding_dim,
            verify_checksum=verify_checksum,
        )
        return cls(
            bundle,
            l2_normalize_inputs=l2_normalize_inputs,
            artifact_path=art_path,
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return self.bundle.metadata

    @property
    def label_map(self) -> dict[str, Any]:
        return self.bundle.label_map

    @property
    def class_names(self) -> tuple[str, ...]:
        return self.bundle.class_names

    @property
    def embedding_dim(self) -> int:
        return self.bundle.embedding_dim

    @property
    def rafdb_mode(self) -> str:
        return self.bundle.rafdb_mode

    @property
    def preprocess(self) -> str:
        return self.bundle.preprocess

    @property
    def model_name(self) -> str:
        return self.bundle.model_name

    @property
    def artifact_type(self) -> str:
        return self.bundle.artifact_type

    @property
    def tuned_logit_bias(self) -> np.ndarray | None:
        raw = self.bundle.metadata.get("postprocess", {}).get("tuned_logit_bias")
        if raw is None:
            return None
        return np.asarray(raw, dtype=np.float64)

    def predict_proba_from_embeddings(
        self,
        embeddings: np.ndarray,
        *,
        extra_logit_bias: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        apply_artifact_postprocess: bool = True,
    ) -> np.ndarray:
        """Predict normalized (N, C) probabilities from raw DINOv3 embeddings."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] == 0:
            raise ArtifactCompatibilityError(
                f"Input embeddings must be a non-empty 2D array; got shape {emb.shape}"
            )
        if emb.shape[1] != self.embedding_dim:
            raise ArtifactCompatibilityError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, got {emb.shape[1]}"
            )
        if not np.all(np.isfinite(emb)):
            raise ArtifactCompatibilityError("Input embeddings contain NaN or infinite values")

        if self.apply_input_l2_norm:
            emb = _l2_normalize_rows(emb)

        probs = self.bundle.predict_proba(emb, apply_postprocess=apply_artifact_postprocess)
        bias_vec = parse_logit_bias(extra_logit_bias, self.class_names)
        if bias_vec is not None:
            probs = apply_logit_bias(probs, bias_vec)
        return _validate_and_normalize_probs(probs, name="ml_probs")

    def predict_proba_batch(
        self,
        backbone: torch.nn.Module,
        batch: torch.Tensor,
        *,
        dl_head: torch.nn.Module | None = None,
        dl_l2_norm: bool = True,
        dl_logit_bias: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        ml_weight: float = 1.0,
        extra_logit_bias: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        apply_artifact_postprocess: bool = True,
    ) -> np.ndarray:
        """Run DINOv3 backbone once per batch and compute classical ML or ML+DL blended probabilities."""
        weight = _validate_unit_weight(ml_weight)
        if dl_head is None and weight < 1.0:
            raise ValueError(
                f"dl_head must be provided when ml_weight < 1.0 (got ml_weight={weight})"
            )

        raw_embeddings = extract_embeddings_batch(backbone, batch, l2_norm=False)
        ml_probs = self.predict_proba_from_embeddings(
            raw_embeddings,
            extra_logit_bias=extra_logit_bias,
            apply_artifact_postprocess=apply_artifact_postprocess,
        )
        if dl_head is None or weight == 1.0:
            return ml_probs

        parsed_dl_bias = parse_logit_bias(dl_logit_bias, self.class_names)
        dl_probs = forward_dl_probs_from_embeddings(
            raw_embeddings,
            dl_head,
            l2_norm=dl_l2_norm,
            logit_bias=parsed_dl_bias,
        )
        return blend_probabilities(ml_probs, dl_probs, ml_weight=weight)

    def predict_image(
        self,
        pil_img: Image.Image,
        backbone: torch.nn.Module,
        post_transform: Any,
        *,
        detections: Sequence[
            tuple[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray] | None]
        ]
        | None = None,
        detector: Callable[[np.ndarray], Sequence[Any]] | None = None,
        crop_margin: float = 0.15,
        crop_fraction: float = 0.7593,
        dl_head: torch.nn.Module | None = None,
        dl_l2_norm: bool = True,
        dl_logit_bias: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        ml_weight: float = 1.0,
        extra_logit_bias: Sequence[float] | np.ndarray | Mapping[str, float] | None = None,
        apply_artifact_postprocess: bool = True,
    ) -> dict[str, Any]:
        """Detect faces (or use center-crop fallback) and predict probabilities on a PIL image."""
        rgb_img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
        resolved_detections = (
            detections
            if detections is not None
            else (detector or detect_faces_with_eyes)(np.asarray(rgb_img))
        )
        boxes, batch = prepare_face_tensors(
            rgb_img,
            resolved_detections,
            post_transform,
            crop_margin=crop_margin,
            crop_fraction=crop_fraction,
        )
        probs = self.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=dl_l2_norm,
            dl_logit_bias=dl_logit_bias,
            ml_weight=ml_weight,
            extra_logit_bias=extra_logit_bias,
            apply_artifact_postprocess=apply_artifact_postprocess,
        )
        used_fallback = len(boxes) == 0
        predictions: list[dict[str, Any]] = []
        for idx, row in enumerate(probs):
            top = int(np.argmax(row))
            predictions.append(
                {
                    "face_index": idx,
                    "box": None if used_fallback else boxes[idx],
                    "label": self.class_names[top],
                    "class_id": top,
                    "confidence": float(row[top]),
                    "probabilities": {
                        name: float(row[c]) for c, name in enumerate(self.class_names)
                    },
                }
            )
        return {
            "boxes": boxes,
            "used_fallback": used_fallback,
            "probabilities": probs,
            "predictions": predictions,
        }


def resolve_ml_weight(ml_weight: float | None, *, blend_dl: bool) -> float:
    """Resolve CLI --ml-weight flag against --blend-dl with strict validation."""
    if ml_weight is None:
        return 0.5 if blend_dl else 1.0
    weight = _validate_unit_weight(ml_weight)
    if not blend_dl and weight < 1.0:
        raise ValueError(
            f"--ml-weight={weight} requires --blend-dl to enable PyTorch DL head blending"
        )
    return weight


def parse_logit_bias_json_arg(
    raw_arg: str | None,
    class_names: Sequence[str],
) -> np.ndarray | None:
    """Parse --logit-bias-json from either inline JSON text or a path to a JSON file."""
    if raw_arg is None:
        return None
    stripped = raw_arg.strip()
    if not stripped:
        raise ValueError("--logit-bias-json must not be empty")
    if stripped[0] in ("{", "["):
        raw_text = stripped
    else:
        candidate = Path(stripped)
        if not candidate.is_file():
            raise FileNotFoundError(f"Logit bias JSON file not found: {candidate}")
        raw_text = candidate.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in --logit-bias-json: {exc}") from exc
    return parse_logit_bias(parsed, class_names)


def load_inference_config(config_path: Path | str) -> dict[str, Any]:
    """Load YAML inference config file with a clear missing-file error."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return cfg


def load_label_map_for_config(
    cfg: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Load and validate outputs/label_map.json if present, else return canonical RAF-DB map."""
    out_dir = Path(cfg.get("outputs_dir", "outputs"))
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    label_map_path = out_dir / "label_map.json"
    if label_map_path.is_file():
        return validate_label_map(json.loads(label_map_path.read_text(encoding="utf-8")))
    return default_label_map()


def load_backbone_and_optional_dl_head(
    cfg: Mapping[str, Any],
    out_dir: Path,
    *,
    blend_dl: bool = False,
    dl_head_path: Path | str | None = None,
) -> tuple[torch.nn.Module, torch.nn.Module | None, dict[str, Any] | None]:
    """Load frozen DINOv3 backbone and, if requested, the matching Stage-1 frozen-embedding DL head.

    Uses ``load_backbone`` + ``load_head`` (rather than overwriting backbone weights with a
    Stage-2 fine-tuned checkpoint) so both classical ML artifacts and the DL MLP head share the
    exact same frozen DINOv3 embedding space in a single backbone forward pass.
    """
    mode = str(cfg.get("preprocess_mode", "harmonized"))
    emb_meta_path = out_dir / "embeddings" / mode / "meta.json"
    use_finetuned = False
    if emb_meta_path.is_file():
        try:
            use_finetuned = bool(json.loads(emb_meta_path.read_text(encoding="utf-8")).get("finetuned", False))
        except Exception:
            use_finetuned = False

    if use_finetuned and (out_dir / "finetuned" / "best.pt").is_file():
        backbone, ft_head, ft_meta = load_fer_models(dict(cfg), out_dir)
        if not blend_dl:
            return backbone, None, None
        return backbone, ft_head, ft_meta

    backbone = load_backbone(dict(cfg))
    if not blend_dl:
        return backbone, None, None

    head_path = Path(dl_head_path) if dl_head_path is not None else out_dir / "head" / "best.pt"
    if not head_path.is_file():
        raise FileNotFoundError(
            f"PyTorch DL head checkpoint not found for --blend-dl: {head_path}. "
            "Train it with scripts/04_train_head.py or omit --blend-dl to run classical ML only."
        )
    device = _module_device(backbone)
    head, head_meta = load_head(head_path, device)
    return backbone, head, head_meta
