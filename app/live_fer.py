import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_raw_post_transform, crop_to_tensor, detect_faces_with_eyes, open_webcam
from src.model_loader import get_logit_bias_vector, load_fer_models, predict_probs_batch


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


def draw_prob_bars(display: np.ndarray, names: list[str], probs: np.ndarray) -> None:
    """Draw a compact semi-transparent probability bar panel on the top-left."""
    panel_w, panel_h = 250, 26 + 24 * len(names)
    roi = display[10 : 10 + panel_h, 10 : 10 + panel_w]
    roi[:] = (roi * 0.35).astype(roi.dtype)
    top_idx = int(np.argmax(probs))
    for i, (name, p) in enumerate(zip(names, probs)):
        y = 30 + i * 24
        color = (80, 220, 100) if i == top_idx else (210, 220, 230)
        cv2.putText(display, f"{name[:8]:8s}", (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        bar_x, bar_w = 104, int(105 * float(p))
        cv2.rectangle(display, (bar_x, y - 10), (bar_x + 105, y + 2), (60, 60, 60), -1)
        if bar_w > 0:
            cv2.rectangle(display, (bar_x, y - 10), (bar_x + bar_w, y + 2), color, -1)
        cv2.putText(display, f"{p * 100:4.0f}%", (214, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


class EmotionSerialSender:
    """Send emotion codes ('0'-'6', '7'=no face) over Serial only when the state changes."""

    def __init__(self, port: str | None = None, baud: int = 115200) -> None:
        self._ser: Any = None
        self._last_code: int | None = None
        if not port:
            return
        try:
            import serial
            from serial.tools import list_ports

            target = port
            if port.lower() == "auto":
                ports = list(list_ports.comports())
                if not ports:
                    print("WARNING: --serial-port auto found no serial devices; continuing without serial.")
                    return
                target = ports[0].device
            self._ser = serial.Serial(target, int(baud), timeout=0.1)
            time.sleep(2.0)  # Arduino/ESP32 resets on serial open
            print(f"Serial RoboEyes connected on {target} @ {baud}")
        except Exception as exc:
            print(f"WARNING: Could not open serial port {port!r} ({exc}); continuing without serial.")
            self._ser = None

    def send(self, code: int) -> None:
        if self._ser is None or code == self._last_code:
            return
        try:
            self._ser.write(f"{int(code)}".encode("ascii"))
            self._last_code = code
        except Exception as exc:
            print(f"WARNING: Serial write failed ({exc}); disabling serial output.")
            self.close()

    def close(self) -> None:
        if self._ser is not None:
            try:
                if self._last_code != 7:
                    self._ser.write(b"7")
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


def main(argv: Sequence[str] | None = None) -> None:
    """Run live webcam facial expression recognition."""
    parser = argparse.ArgumentParser(description="Live OpenCV webcam FER (DINOv3).")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV webcam device index.")
    parser.add_argument("--serial-port", type=str, default=None, help="Serial port (e.g. COM3, /dev/cu.usbserial-*, or 'auto') for RoboEyes OLED.")
    parser.add_argument("--serial-baud", type=int, default=115200, help="Serial baud rate (default: 115200).")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]

    post_transform = build_raw_post_transform(cfg)

    backbone, head, head_meta = load_fer_models(cfg, out_dir)
    device = next(backbone.parameters()).device
    if device.type == "cuda":
        print(f"Running on GPU: {torch.cuda.get_device_name(0)} (fp16 autocast enabled)")
    elif device.type == "mps":
        print("Running on Apple Silicon GPU (MPS, fp32)")
    else:
        print("WARNING: No GPU (CUDA/MPS) available in this Python environment; running on CPU (fp32).")
    l2_norm = bool(head_meta.get("l2_normalize", True))
    logit_bias = get_logit_bias_vector(cfg, names)
    crop_margin = float(cfg.get("crop_margin", 0.15))

    cap = open_webcam(int(args.camera_index))
    serial_tx = EmotionSerialSender(args.serial_port, int(args.serial_baud))

    win_name = "Live FER (DINOv3)"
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

            display = frame_bgr.copy()
            h_img, w_img = display.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detections = detect_faces_with_eyes(rgb)

            if detections:
                pil_full = Image.fromarray(rgb)
                boxes = [b for b, _ in detections]
                tensors = [
                    crop_to_tensor(pil_full, b, post_transform, crop_margin=crop_margin, eyes=eyes)
                    for b, eyes in detections
                ]
                batch = torch.stack(tensors)
                probs = predict_probs_batch(
                    backbone, head, batch, l2_norm=l2_norm, logit_bias=logit_bias
                )
                tracks = update_tracks(tracks, boxes, probs)
            else:
                tracks = update_tracks(tracks, [], np.empty((0, len(names)), dtype=np.float32))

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
                draw_prob_bars(display, names, primary.ema_probs)
                serial_tx.send(int(np.argmax(primary.ema_probs)))
            else:
                cv2.putText(display, "No face detected", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 180, 255), 2, cv2.LINE_AA)
                serial_tx.send(7)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            fps = 0.2 * inst_fps + 0.8 * fps if fps > 0 else inst_fps
            last_t = now
            cv2.putText(display, f"FPS: {fps:.1f}", (w_img - 130, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            bar = display[h_img - 34 : h_img, 0:w_img]
            bar[:] = (bar * 0.35).astype(bar.dtype)
            cv2.putText(display, status_msg, (14, h_img - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                screenshots_dir.mkdir(parents=True, exist_ok=True)
                out_path = screenshots_dir / f"fer_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
                cv2.imwrite(str(out_path), display)
                status_msg = f"Saved {out_path.name}"
    finally:
        serial_tx.close()
        reader.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
