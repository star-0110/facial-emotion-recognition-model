from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_raw_post_transform, crop_to_tensor, detect_faces_with_eyes
from src.ml.artifacts import ArtifactCompatibilityError
from src.ml.inference import (
    ClassicalFERPredictor,
    load_backbone_and_optional_dl_head,
    load_inference_config,
    load_label_map_for_config,
    parse_logit_bias_json_arg,
    resolve_ml_weight,
)
from src.model_loader import get_logit_bias_vector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict facial expression(s) on a single image using a trained classical ML artifact (with optional ML+DL blending)."
    )
    parser.add_argument("image_path", type=Path, help="Path to input image.")
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("outputs/ml/best_ensemble.joblib"),
        help="Path to classical ML .joblib artifact (default: outputs/ml/best_ensemble.joblib).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to inference YAML config (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--blend-dl",
        action="store_true",
        help="Enable probability blending with the frozen-embedding PyTorch DL head.",
    )
    parser.add_argument(
        "--ml-weight",
        type=float,
        default=None,
        help="Weight for classical ML probabilities in [0, 1] (default: 0.5 with --blend-dl, else 1.0).",
    )
    parser.add_argument(
        "--no-artifact-postprocess",
        action="store_true",
        help="Disable the artifact's saved OOF post-processing pipeline (calibration + tuned logit bias).",
    )
    parser.add_argument(
        "--logit-bias-json",
        type=str,
        default=None,
        help="Optional extra per-class logit bias as a JSON object/array string or path to a JSON file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit structured JSON output instead of human-readable text.",
    )
    return parser


def _resolve_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def run_predict_image(args: argparse.Namespace) -> dict[str, Any]:
    ml_weight = resolve_ml_weight(args.ml_weight, blend_dl=bool(args.blend_dl))

    config_path = _resolve_path(args.config)
    cfg = load_inference_config(config_path)
    label_map = load_label_map_for_config(cfg, PROJECT_ROOT)

    image_path = _resolve_path(args.image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image_path}")
    try:
        with Image.open(image_path) as raw_img:
            pil_img = raw_img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Failed to open image {image_path}: {exc}") from exc

    artifact_path = _resolve_path(args.artifact)
    predictor = ClassicalFERPredictor.from_artifact(
        artifact_path,
        expected_label_map=label_map,
        expected_mode=cfg.get("preprocess_mode"),
    )
    extra_logit_bias = parse_logit_bias_json_arg(
        args.logit_bias_json, predictor.class_names
    )

    out_dir = Path(cfg.get("outputs_dir", "outputs"))
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    loader_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if getattr(args, "emit_json", False)
        else contextlib.nullcontext()
    )
    with loader_ctx:
        backbone, dl_head, head_meta = load_backbone_and_optional_dl_head(
            cfg, out_dir, blend_dl=bool(args.blend_dl)
        )
    dl_l2_norm = bool(head_meta.get("l2_normalize", True)) if head_meta is not None else True
    dl_logit_bias = (
        get_logit_bias_vector(cfg, list(predictor.class_names)) if dl_head is not None else None
    )

    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(cfg.get("crop_margin", 0.15))
    post_transform = build_raw_post_transform(cfg)

    result = predictor.predict_image(
        pil_img,
        backbone,
        post_transform,
        detector=detect_faces_with_eyes,
        crop_margin=crop_margin,
        crop_fraction=crop_fraction,
        dl_head=dl_head,
        dl_l2_norm=dl_l2_norm,
        dl_logit_bias=dl_logit_bias,
        ml_weight=ml_weight,
        extra_logit_bias=extra_logit_bias,
        apply_artifact_postprocess=not bool(args.no_artifact_postprocess),
    )

    return {
        "image_path": str(image_path),
        "artifact": str(artifact_path),
        "model_name": predictor.model_name,
        "artifact_type": predictor.artifact_type,
        "mode": "ml_dl_blend" if args.blend_dl else "classical_ml",
        "ml_weight": float(ml_weight),
        "apply_artifact_postprocess": not bool(args.no_artifact_postprocess),
        "used_fallback": bool(result["used_fallback"]),
        "predictions": result["predictions"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_predict_image(args)
    except (FileNotFoundError, ArtifactCompatibilityError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.emit_json:
        print(json.dumps(payload, indent=2))
        return 0

    if payload["used_fallback"]:
        print("No face detected; falling back to center-crop harmonize.")

    mode_str = (
        f"ML+DL blend (ml_weight={payload['ml_weight']:.2f})"
        if payload["mode"] == "ml_dl_blend"
        else f"Classical ML ({payload['model_name']})"
    )
    print(f"Mode: {mode_str}")
    for entry in payload["predictions"]:
        dist = {k: round(float(v), 3) for k, v in entry["probabilities"].items()}
        print(
            f"Face {entry['face_index']}: {entry['label']} ({entry['confidence']:.2%}) | {dist}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
