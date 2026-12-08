from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import detect_largest_face


def _count_images(eval_dir: Path, names: list[str]) -> dict[str, int]:
    """Count saved images per emotion subfolder."""
    counts: dict[str, int] = {}
    for name in names:
        folder = eval_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        counts[name] = sum(1 for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return counts


def main() -> None:
    """Capture full webcam frames labeled by pressing keys 0-6."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]
    eval_dir = PROJECT_ROOT / "data" / "webcam_eval"
    counts = _count_images(eval_dir, names)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    win_name = "Webcam Eval Capture"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, 1120, 720)

    last_saved = "Press 0-6 to capture full frame | q to quit"
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            display = frame_bgr.copy()
            h_img, w_img = display.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            box = detect_largest_face(rgb)
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(display, (x, y), (x + w, y + h), (80, 220, 100), 2)
                cv2.putText(display, "FACE OK", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 100), 2, cv2.LINE_AA)

            # Semi-transparent dark sidebar for readable legend & counts
            panel_w, panel_h = 230, 32 + 28 * (len(names) + 2)
            roi = display[10 : 10 + panel_h, 10 : 10 + panel_w]
            roi[:] = (roi * 0.35).astype(roi.dtype)

            y_text = 36
            total = sum(counts.values())
            cv2.putText(display, f"Captured: {total}", (22, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            y_text += 28
            for i, name in enumerate(names):
                text = f"[{i}] {name}: {counts[name]}"
                cv2.putText(display, text, (22, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 240, 255), 1, cv2.LINE_AA)
                y_text += 28
            cv2.putText(display, "[q] quit", (22, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 190, 190), 1, cv2.LINE_AA)

            # Bottom status bar
            bar = display[h_img - 36 : h_img, 0:w_img]
            bar[:] = (bar * 0.35).astype(bar.dtype)
            status_color = (80, 220, 100) if box is not None else (80, 180, 255)
            cv2.putText(display, last_saved, (14, h_img - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1, cv2.LINE_AA)

            cv2.imshow(win_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("0") <= key <= ord("6"):
                idx = key - ord("0")
                if idx < len(names):
                    lbl = names[idx]
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    save_path = eval_dir / lbl / f"{ts}.jpg"
                    cv2.imwrite(str(save_path), frame_bgr)
                    counts[lbl] += 1
                    last_saved = f"Saved {lbl}: {save_path.name}"
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
