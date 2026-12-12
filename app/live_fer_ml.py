from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import (
    build_raw_post_transform,
    crop_to_tensor,
    detect_faces_with_eyes,
    open_webcam,
)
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


@dataclass
class FaceTrack:
    """Tracked face state for temporal EMA probability smoothing."""

    box: tuple[int, int, int, int]
    ema_probs: np.ndarray
    missed: int = 0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute IoU for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def update_tracks(
    tracks: list[FaceTrack],
    boxes: list[tuple[int, int, int, int]],
    probs: np.ndarray,
    alpha: float = 0.4,
    iou_thresh: float = 0.3,
    max_missed: int = 10,
) -> list[FaceTrack]:
    """Match detections to tracks by greedy IoU and update per-track EMA probabilities."""
    used_tracks: set[int] = set()
    matched_tracks: list[FaceTrack] = []

    for box, p in zip(boxes, probs):
        best_i, best_score = -1, iou_thresh
        for i, tr in enumerate(tracks):
            if i in used_tracks:
                continue
            score = _iou(box, tr.box)
            if score >= best_score:
                best_score = score
                best_i = i
        if best_i >= 0:
            used_tracks.add(best_i)
            tr = tracks[best_i]
            tr.box = box
            tr.ema_probs = alpha * p + (1.0 - alpha) * tr.ema_probs
            tr.missed = 0
            matched_tracks.append(tr)
        else:
            matched_tracks.append(FaceTrack(box=box, ema_probs=p.copy(), missed=0))

    for i, tr in enumerate(tracks):
        if i not in used_tracks:
            tr.missed += 1
            if tr.missed <= max_missed:
                matched_tracks.append(tr)
    return matched_tracks


class LatestFrameReader:
    """Daemon thread that keeps only the latest webcam frame to prevent buffer lag."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ok = True
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        fails = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                fails = 0
                with self._lock:
                    self._ok = True
                    self._frame = frame
            else:
                fails += 1
                if fails >= 15:
                    with self._lock:
                        self._ok = False
                    break
                time.sleep(0.02)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            return self._ok, None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)


def format_mode_label(
    model_name: str,
    *,
    blend_dl: bool,
    ml_weight: float,
) -> str:
    """Format a compact HUD label describing the active Classical ML or ML+DL Blend mode."""
    if blend_dl:
        ml_pct = int(round(float(ml_weight) * 100))
        dl_pct = 100 - ml_pct
        return f"Mode: ML+DL Blend (ML {ml_pct}% / DL {dl_pct}%)"
    return f"Mode: Classical ML ({model_name})"


def draw_prob_bars(
    display: np.ndarray,
    names: Sequence[str],
    probs: np.ndarray,
    *,
    mode_label: str | None = None,
) -> None:
    """Draw a compact semi-transparent probability bar panel (with mode header) on the top-left."""
    h_img, w_img = display.shape[:2]
    header_h = 22 if mode_label else 0
    panel_w = min(max(260, 290 if mode_label else 250), max(1, w_img - 20))
    panel_h = min(26 + header_h + 24 * len(names), max(1, h_img - 20))
    roi = display[10 : 10 + panel_h, 10 : 10 + panel_w]
    roi[:] = (roi * 0.35).astype(roi.dtype)

    if mode_label:
        cv2.putText(
            display,
            mode_label,
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (130, 230, 255),
            1,
            cv2.LINE_AA,
        )

    top_idx = int(np.argmax(probs))
    y_offset = 30 + header_h
    for i, (name, p) in enumerate(zip(names, probs)):
        y = y_offset + i * 24
        if y + 4 >= h_img:
            break
        color = (80, 220, 100) if i == top_idx else (210, 220, 230)
        cv2.putText(
            display,
            f"{name[:8]:8s}",
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        bar_x = 104
        bar_max = max(20, min(105, panel_w - 155))
        bar_w = int(bar_max * float(p))
        cv2.rectangle(display, (bar_x, y - 10), (bar_x + bar_max, y + 2), (60, 60, 60), -1)
        if bar_w > 0:
            cv2.rectangle(display, (bar_x, y - 10), (bar_x + bar_w, y + 2), color, -1)
        cv2.putText(
            display,
            f"{p * 100:4.0f}%",
            (bar_x + bar_max + 6, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def process_frame(
    frame_bgr: np.ndarray,
    predictor: ClassicalFERPredictor,
    backbone: torch.nn.Module,
    post_transform: Any,
    tracks: list[FaceTrack],
    *,
    crop_margin: float = 0.15,
    crop_fraction: float = 0.7593,
    detector: Callable[[np.ndarray], Sequence[Any]] | None = None,
    dl_head: torch.nn.Module | None = None,
    dl_l2_norm: bool = True,
    dl_logit_bias: np.ndarray | None = None,
    ml_weight: float = 1.0,
    extra_logit_bias: np.ndarray | None = None,
    apply_artifact_postprocess: bool = True,
    ema_alpha: float = 0.4,
) -> tuple[list[FaceTrack], list[tuple[int, int, int, int]], np.ndarray]:
    """Run face detection, shared preprocessing, ML/blend inference, and EMA tracking on one BGR frame."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    detect_fn = detector or detect_faces_with_eyes
    detections = detect_fn(rgb)

    if detections:
        pil_full = Image.fromarray(rgb)
        boxes = [
            (int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b, _ in detections
        ]
        tensors = [
            crop_to_tensor(
                pil_full,
                b,
                post_transform,
                crop_margin=crop_margin,
                crop_fraction=crop_fraction,
                eyes=eyes,
            )
            for b, eyes in detections
        ]
        batch = torch.stack(tensors)
        probs = predictor.predict_proba_batch(
            backbone,
            batch,
            dl_head=dl_head,
            dl_l2_norm=dl_l2_norm,
            dl_logit_bias=dl_logit_bias,
            ml_weight=ml_weight,
            extra_logit_bias=extra_logit_bias,
            apply_artifact_postprocess=apply_artifact_postprocess,
        )
        updated_tracks = update_tracks(tracks, boxes, probs, alpha=ema_alpha)
        return updated_tracks, boxes, probs

    empty_probs = np.empty((0, len(predictor.class_names)), dtype=np.float64)
    updated_tracks = update_tracks(tracks, [], empty_probs, alpha=ema_alpha)
    return updated_tracks, [], empty_probs


def render_overlay(
    display: np.ndarray,
    tracks: Sequence[FaceTrack],
    names: Sequence[str],
    *,
    mode_label: str,
    fps: float,
    status_msg: str,
) -> np.ndarray:
    """Render bounding boxes, probability bars, active mode badge, FPS, and status bar onto display."""
    h_img, w_img = display.shape[:2]
    active = [t for t in tracks if t.missed == 0]
    for tr in active:
        x, y, w, h = tr.box
        cls_idx = int(np.argmax(tr.ema_probs))
        conf = float(tr.ema_probs[cls_idx])
        cv2.rectangle(display, (x, y), (x + w, y + h), (80, 220, 100), 2)
        cv2.putText(
            display,
            f"{names[cls_idx]} {conf * 100:.0f}%",
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (80, 220, 100),
            2,
            cv2.LINE_AA,
        )

    if active:
        primary = max(active, key=lambda t: t.box[2] * t.box[3])
        draw_prob_bars(display, names, primary.ema_probs, mode_label=mode_label)
    else:
        cv2.putText(
            display,
            mode_label,
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 230, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            "No face detected",
            (18, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (80, 180, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (max(10, w_img - 130), 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if h_img >= 40:
        bar = display[h_img - 34 : h_img, 0:w_img]
        bar[:] = (bar * 0.35).astype(bar.dtype)
        cv2.putText(
            display,
            status_msg,
            (14, h_img - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return display


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live OpenCV webcam facial expression recognition with a classical ML artifact (or ML+DL blend)."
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
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV webcam device index (default: 0).",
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
    return parser


def _resolve_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def main(argv: Sequence[str] | None = None) -> int:
    """Run live webcam facial expression recognition with classical ML or ML+DL blending."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ml_weight = resolve_ml_weight(args.ml_weight, blend_dl=bool(args.blend_dl))
        cfg = load_inference_config(_resolve_path(args.config))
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

        out_dir = Path(cfg.get("outputs_dir", "outputs"))
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir

        backbone, dl_head, head_meta = load_backbone_and_optional_dl_head(
            cfg, out_dir, blend_dl=bool(args.blend_dl)
        )
    except (FileNotFoundError, ArtifactCompatibilityError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    device = next((p.device for p in backbone.parameters()), torch.device("cpu"))
    if device.type == "cuda":
        print(f"Running on GPU: {torch.cuda.get_device_name(0)} (fp16 autocast enabled)")
    elif device.type == "mps":
        print("Running on Apple Silicon GPU (MPS, fp32)")
    else:
        print(
            "WARNING: No GPU (CUDA/MPS) available in this Python environment; running on CPU (fp32)."
        )

    dl_l2_norm = bool(head_meta.get("l2_normalize", True)) if head_meta is not None else True
    dl_logit_bias = (
        get_logit_bias_vector(cfg, list(predictor.class_names)) if dl_head is not None else None
    )
    crop_margin = float(cfg.get("crop_margin", 0.15))
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    post_transform = build_raw_post_transform(cfg)
    mode_label = format_mode_label(
        predictor.model_name, blend_dl=bool(args.blend_dl), ml_weight=ml_weight
    )
    print(mode_label)

    try:
        cap = open_webcam(int(args.camera_index))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    win_name = f"Live FER ({mode_label})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, 1120, 720)

    reader = LatestFrameReader(cap)
    tracks: list[FaceTrack] = []
    screenshots_dir = out_dir / "screenshots"
    last_t = time.perf_counter()
    fps = 0.0
    status_msg = "[s] save screenshot | [q / Esc / X] quit"

    try:
        while True:
            ok, frame_bgr = reader.read()
            if not ok:
                break
            if frame_bgr is None:
                time.sleep(0.01)
                continue

            tracks, _, _ = process_frame(
                frame_bgr,
                predictor,
                backbone,
                post_transform,
                tracks,
                crop_margin=crop_margin,
                crop_fraction=crop_fraction,
                detector=detect_faces_with_eyes,
                dl_head=dl_head,
                dl_l2_norm=dl_l2_norm,
                dl_logit_bias=dl_logit_bias,
                ml_weight=ml_weight,
                extra_logit_bias=extra_logit_bias,
                apply_artifact_postprocess=not bool(args.no_artifact_postprocess),
            )

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            fps = 0.2 * inst_fps + 0.8 * fps if fps > 0 else inst_fps
            last_t = now

            display = render_overlay(
                frame_bgr.copy(),
                tracks,
                list(predictor.class_names),
                mode_label=mode_label,
                fps=fps,
                status_msg=status_msg,
            )

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                screenshots_dir.mkdir(parents=True, exist_ok=True)
                out_path = (
                    screenshots_dir
                    / f"fer_ml_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
                )
                cv2.imwrite(str(out_path), display)
                status_msg = f"Saved {out_path.name}"
    finally:
        reader.stop()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
