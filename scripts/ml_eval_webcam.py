from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_raw_post_transform, crop_to_tensor, detect_faces_with_eyes
from src.ml.artifacts import ArtifactCompatibilityError
from src.ml.evaluation import compute_metrics
from src.ml.inference import (
    ClassicalFERPredictor,
    load_backbone_and_optional_dl_head,
    load_inference_config,
    load_label_map_for_config,
    parse_logit_bias_json_arg,
    resolve_ml_weight,
)
from src.model_loader import get_logit_bias_vector


_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a classical ML artifact (or ML+DL blend) on data/webcam_eval/."
    )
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
        "--eval-dir",
        type=Path,
        default=Path("data/webcam_eval"),
        help="Directory with per-class subfolders of webcam evaluation images (default: data/webcam_eval).",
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
        help="Disable the artifact's saved OOF post-processing pipeline.",
    )
    parser.add_argument(
        "--logit-bias-json",
        type=str,
        default=None,
        help="Optional extra per-class logit bias as a JSON object/array string or path to a JSON file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for backbone forward pass (default: from config.yaml).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save structured evaluation metrics JSON.",
    )
    return parser


def _resolve_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def collect_webcam_samples(
    eval_dir: Path,
    class_names: Sequence[str],
) -> tuple[list[tuple[Path, int]], dict[str, int]]:
    samples: list[tuple[Path, int]] = []
    per_class_counts: dict[str, int] = {}
    for cls_idx, name in enumerate(class_names):
        folder = eval_dir / name
        imgs = (
            sorted(
                p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            )
            if folder.is_dir()
            else []
        )
        per_class_counts[name] = len(imgs)
        for p in imgs:
            samples.append((p, cls_idx))
    return samples, per_class_counts


def predict_webcam_samples(
    samples: Sequence[tuple[Path, int]],
    predictor: ClassicalFERPredictor,
    backbone: torch.nn.Module,
    post_transform: Any,
    *,
    crop_fraction: float,
    crop_margin: float,
    batch_size: int,
    detector: Callable[[np.ndarray], Sequence[Any]] | None = None,
    dl_head: torch.nn.Module | None = None,
    dl_l2_norm: bool = True,
    dl_logit_bias: np.ndarray | None = None,
    ml_weight: float = 1.0,
    extra_logit_bias: np.ndarray | None = None,
    apply_artifact_postprocess: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Detect faces (largest face or center-crop fallback) and predict probabilities in batches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer; got {batch_size}")

    detect_fn = detector or detect_faces_with_eyes
    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    no_face_count = 0

    for img_path, cls_idx in samples:
        with Image.open(img_path) as raw_img:
            pil_img = raw_img.convert("RGB")
        detections = detect_fn(np.asarray(pil_img))
        if not detections:
            no_face_count += 1
            box, eyes = None, None
        else:
            box, eyes = max(detections, key=lambda d: d[0][2] * d[0][3])
        tensors.append(
            crop_to_tensor(
                pil_img,
                box,
                post_transform,
                crop_margin=crop_margin,
                crop_fraction=crop_fraction,
                eyes=eyes,
            )
        )
        labels.append(cls_idx)

    prob_parts = [
        predictor.predict_proba_batch(
            backbone,
            torch.stack(tensors[start : start + batch_size]),
            dl_head=dl_head,
            dl_l2_norm=dl_l2_norm,
            dl_logit_bias=dl_logit_bias,
            ml_weight=ml_weight,
            extra_logit_bias=extra_logit_bias,
            apply_artifact_postprocess=apply_artifact_postprocess,
        )
        for start in range(0, len(tensors), batch_size)
    ]
    return np.concatenate(prob_parts, axis=0), np.asarray(labels, dtype=np.int64), no_face_count


def run_eval_webcam(args: argparse.Namespace) -> dict[str, Any]:
    ml_weight = resolve_ml_weight(args.ml_weight, blend_dl=bool(args.blend_dl))

    config_path = _resolve_path(args.config)
    cfg = load_inference_config(config_path)
    label_map = load_label_map_for_config(cfg, PROJECT_ROOT)

    artifact_path = _resolve_path(args.artifact)
    predictor = ClassicalFERPredictor.from_artifact(
        artifact_path,
        expected_label_map=label_map,
        expected_mode=cfg.get("preprocess_mode"),
    )
    extra_logit_bias = parse_logit_bias_json_arg(
        args.logit_bias_json, predictor.class_names
    )

    eval_dir = _resolve_path(args.eval_dir)
    samples, per_class_counts = collect_webcam_samples(eval_dir, predictor.class_names)
    if not samples:
        raise FileNotFoundError(
            f"No images found in {eval_dir}. "
            "Capture webcam evaluation images with scripts/capture_webcam_eval.py first."
        )

    out_dir = Path(cfg.get("outputs_dir", "outputs"))
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    backbone, dl_head, head_meta = load_backbone_and_optional_dl_head(
        cfg, out_dir, blend_dl=bool(args.blend_dl)
    )
    dl_l2_norm = bool(head_meta.get("l2_normalize", True)) if head_meta is not None else True
    dl_logit_bias = (
        get_logit_bias_vector(cfg, list(predictor.class_names)) if dl_head is not None else None
    )

    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(cfg.get("crop_margin", 0.15))
    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 32))
    post_transform = build_raw_post_transform(cfg)

    probs, labels_arr, no_face_count = predict_webcam_samples(
        samples,
        predictor,
        backbone,
        post_transform,
        crop_fraction=crop_fraction,
        crop_margin=crop_margin,
        batch_size=batch_size,
        detector=detect_faces_with_eyes,
        dl_head=dl_head,
        dl_l2_norm=dl_l2_norm,
        dl_logit_bias=dl_logit_bias,
        ml_weight=ml_weight,
        extra_logit_bias=extra_logit_bias,
        apply_artifact_postprocess=not bool(args.no_artifact_postprocess),
    )
    preds = np.argmax(probs, axis=1).astype(np.int64)
    metrics = compute_metrics(labels_arr, preds)

    report = {
        "artifact": str(artifact_path),
        "model_name": predictor.model_name,
        "artifact_type": predictor.artifact_type,
        "eval_dir": str(eval_dir),
        "mode": "ml_dl_blend" if args.blend_dl else "classical_ml",
        "ml_weight": float(ml_weight),
        "apply_artifact_postprocess": not bool(args.no_artifact_postprocess),
        "crop_margin": crop_margin,
        "crop_fraction": crop_fraction,
        "class_names": list(predictor.class_names),
        "per_class_counts": per_class_counts,
        "total_images": int(len(samples)),
        "no_face_count": int(no_face_count),
        "metrics": metrics,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_eval_webcam(args)
    except (FileNotFoundError, ArtifactCompatibilityError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    metrics = report["metrics"]
    mode_str = (
        f"ML+DL blend (ml_weight={report['ml_weight']:.2f})"
        if report["mode"] == "ml_dl_blend"
        else f"Classical ML ({report['model_name']})"
    )
    print("Per-class webcam_eval counts:", report["per_class_counts"])
    print(
        f"Total images: {report['total_images']}, "
        f"frames with no face detected: {report['no_face_count']}"
    )
    print(
        f"[{mode_str}] 7-class Acc={metrics['accuracy']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | "
        f"excl_neutral Acc={metrics['excl_neutral_accuracy']:.4f} | "
        f"excl_neutral Macro-F1={metrics['excl_neutral_macro_f1']:.4f}"
    )
    print(
        f"Minority recall: disgust={metrics['disgust_recall']:.4f}, "
        f"fear={metrics['fear_recall']:.4f}"
    )
    print(
        "Per-class recall:",
        {k: round(float(v), 4) for k, v in metrics["per_class_recall"].items()},
    )
    print(
        f"Confusion matrix (labels={report['class_names']}):\n"
        f"{np.asarray(metrics['confusion_matrix'], dtype=np.int64)}"
    )
    if args.output_json is not None:
        print(f"Saved evaluation report JSON to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
