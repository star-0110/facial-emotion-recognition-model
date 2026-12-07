"""Modular image preprocessing for RAF-DB training and live inference.

Edit this module to experiment with normalization, resizing, or cleaning.
"""

import random
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

_HAAR_CASCADE: cv2.CascadeClassifier | None = None


def get_haar_cascade() -> cv2.CascadeClassifier:
    """Return a cached OpenCV bundled Haar frontal-face cascade."""
    global _HAAR_CASCADE
    if _HAAR_CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _HAAR_CASCADE = cv2.CascadeClassifier(path)
        if _HAAR_CASCADE.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {path}")
    return _HAAR_CASCADE


def detect_faces(img_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect all faces in an RGB uint8 array as (x, y, w, h) boxes."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_side = max(20, min(w, h) // 10)
    boxes = get_haar_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(min_side, min_side)
    )
    return [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in boxes]


def detect_largest_face(img_rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect faces in an RGB uint8 array and return the largest (x, y, w, h) box or None."""
    boxes = detect_faces(img_rgb)
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_with_margin(
    pil_img: Image.Image, box: tuple[int, int, int, int], margin: float = 0.10
) -> Image.Image:
    """Crop PIL image around (x, y, w, h) expanded by margin on each side."""
    w, h = pil_img.size
    x, y, bw, bh = box
    mx = int(round(bw * margin))
    my = int(round(bh * margin))
    x0 = max(0, x - mx)
    y0 = max(0, y - my)
    x1 = min(w, x + bw + mx)
    y1 = min(h, y + bh + my)
    return pil_img.crop((x0, y0, x1, y1))


def harmonize(pil_img: Image.Image, crop_fraction: float = 0.7593) -> Image.Image:
    """Harmonize hi-res images to match 100x100 tight face crops via center-crop + INTER_AREA."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    if max(pil_img.size) <= 100:
        return pil_img

    w, h = pil_img.size
    cw = max(1, int(round(w * crop_fraction)))
    ch = max(1, int(round(h * crop_fraction)))
    left = (w - cw) // 2
    top = (h - ch) // 2
    cropped = pil_img.crop((left, top, left + cw, top + ch))
    arr = cv2.resize(np.asarray(cropped), (100, 100), interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr)


def _degrade_hires(pil_img: Image.Image) -> Image.Image:
    """Apply random downscale, JPEG compression, mild blur, and 20% grayscale to hi-res images."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    if pil_img.size == (100, 100):
        return pil_img

    arr = np.asarray(pil_img)
    h, w = arr.shape[:2]
    s = random.randint(40, 100)
    small = cv2.resize(arr, (s, s), interpolation=cv2.INTER_AREA)
    arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    quality = random.randint(20, 70)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if dec is not None:
            arr = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    k = random.choice((3, 5))
    arr = cv2.GaussianBlur(arr, (k, k), 0)

    if random.random() < 0.20:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(arr)


def _tightface_harmonize(pil_img: Image.Image, crop_fraction: float) -> Image.Image:
    """Detect face with Haar, crop with 10% margin (fallback: center crop), then harmonize."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    box = detect_largest_face(np.asarray(pil_img))
    if box is not None:
        cropped = crop_with_margin(pil_img, box, margin=0.10)
        return harmonize(cropped, crop_fraction=1.0)
    return harmonize(pil_img, crop_fraction=crop_fraction)


def build_transform(config: dict[str, Any]) -> transforms.Compose:
    """Build deterministic preprocessing transform for raw/harmonized/degraded/tightface."""
    mode = config.get("preprocess_mode", "harmonized")
    crop_fraction = float(config.get("harmonize_crop_fraction", 0.7593))
    size = int(config["image_size"])
    mean = tuple(float(v) for v in config["mean"])
    std = tuple(float(v) for v in config["std"])

    steps: list[Any] = []
    if mode == "harmonized":
        steps.append(transforms.Lambda(lambda img: harmonize(img, crop_fraction=crop_fraction)))
    elif mode == "degraded":
        steps.append(transforms.Lambda(lambda img: harmonize(_degrade_hires(img), crop_fraction=crop_fraction)))
    elif mode == "tightface":
        steps.append(transforms.Lambda(lambda img: _tightface_harmonize(img, crop_fraction=crop_fraction)))
    elif mode != "raw":
        raise ValueError(f"Unknown preprocess_mode: {mode!r}")

    steps.extend([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(steps)


def preprocess_pil(image: Image.Image, transform: transforms.Compose) -> torch.Tensor:
    """Convert any PIL image to RGB and apply the preprocessing transform."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return transform(image)
