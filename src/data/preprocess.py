"""Modular image preprocessing for RAF-DB training and live inference.

Edit this module to experiment with normalization, resizing, or cleaning.
"""

import random
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

_HAAR_CASCADE: Any = None
_YUNET_DETECTOR: Any = None
_DEFAULT_YUNET_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_dhash(img_rgb: Image.Image) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale) for an RGB image."""
    gray = np.asarray(img_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
    diff = gray[:, 1:] > gray[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def get_haar_cascade() -> Any:
    """Return a cached OpenCV bundled Haar frontal-face cascade."""
    global _HAAR_CASCADE
    if _HAAR_CASCADE is None:
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None:
            raise RuntimeError(
                "cv2.CascadeClassifier is unavailable in this OpenCV build; "
                "use opencv-python<5 or provide the YuNet ONNX model."
            )
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _HAAR_CASCADE = cascade_cls(path)
        if _HAAR_CASCADE.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {path}")
    return _HAAR_CASCADE


def _get_yunet_detector(model_path: Path = _DEFAULT_YUNET_PATH) -> Any:
    """Return a cached OpenCV YuNet FaceDetectorYN if the ONNX file exists, else None."""
    global _YUNET_DETECTOR
    if _YUNET_DETECTOR is None and model_path.exists():
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000
        )
    return _YUNET_DETECTOR


def detect_faces_haar(img_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect all faces using the bundled Haar cascade."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_side = max(20, min(w, h) // 10)
    boxes = get_haar_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(min_side, min_side)
    )
    return [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in boxes]


def detect_faces_with_eyes(
    img_rgb: np.ndarray,
) -> list[tuple[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray] | None]]:
    """Detect faces using YuNet (or Haar fallback) as ((x, y, w, h), (left_eye, right_eye) | None)."""
    detector = _get_yunet_detector()
    if detector is None:
        return [(b, None) for b in detect_faces_haar(img_rgb)]

    h, w = img_rgb.shape[:2]
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr)
    if faces is None:
        return []
    out: list[tuple[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray] | None]] = []
    for row in faces:
        x, y, bw, bh = int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3]))
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        if x1 > x0 and y1 > y0:
            eyes = (row[4:6].astype(np.float32), row[6:8].astype(np.float32))
            out.append(((x0, y0, x1 - x0, y1 - y0), eyes))
    return out


def detect_faces(img_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect all faces using YuNet (with automatic Haar fallback) as (x, y, w, h) boxes."""
    return [b for b, _ in detect_faces_with_eyes(img_rgb)]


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


def degrade_hires(
    pil_img: Image.Image,
    degrade_all: bool = False,
    downscale_prob: float = 1.0,
    min_scale: int = 48,
    jpeg_prob: float = 1.0,
    jpeg_quality: tuple[int, int] = (20, 70),
    blur_prob: float = 1.0,
    blur_kernels: tuple[int, ...] = (3, 5),
    grayscale_prob: float = 0.30,
    noise_prob: float = 0.0,
    noise_std_range: tuple[float, float] = (3.0, 8.0),
) -> Image.Image:
    """Apply probabilistic downscale, JPEG compression, mild blur, grain, and grayscale."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    if not degrade_all and max(pil_img.size) <= 100:
        return pil_img

    arr = np.asarray(pil_img)
    h, w = arr.shape[:2]
    if random.random() < downscale_prob:
        s = random.randint(min_scale, 100)
        small = cv2.resize(arr, (s, s), interpolation=cv2.INTER_AREA)
        arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if random.random() < jpeg_prob:
        quality = random.randint(jpeg_quality[0], jpeg_quality[1])
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                arr = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    if random.random() < blur_prob:
        k = random.choice(blur_kernels)
        arr = cv2.GaussianBlur(arr, (k, k), 0)

    if random.random() < noise_prob:
        sigma = random.uniform(noise_std_range[0], noise_std_range[1])
        grain = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + grain, 0.0, 255.0).astype(np.uint8)

    if random.random() < grayscale_prob:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(arr)


def _tightface_harmonize(pil_img: Image.Image, crop_fraction: float, crop_margin: float = 0.15) -> Image.Image:
    """Detect face with Haar, crop with margin (fallback: center crop), then harmonize."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    box = detect_largest_face(np.asarray(pil_img))
    if box is not None:
        cropped = crop_with_margin(pil_img, box, margin=crop_margin)
        return harmonize(cropped, crop_fraction=1.0)
    return harmonize(pil_img, crop_fraction=crop_fraction)


def build_transform(config: dict[str, Any]) -> transforms.Compose:
    """Build deterministic preprocessing transform for raw/harmonized/degraded/tightface."""
    mode = config.get("preprocess_mode", "harmonized")
    crop_fraction = float(config.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(config.get("crop_margin", 0.15))
    size = int(config["image_size"])
    mean = tuple(float(v) for v in config["mean"])
    std = tuple(float(v) for v in config["std"])

    steps: list[Any] = []
    if mode == "harmonized":
        steps.append(transforms.Lambda(lambda img: harmonize(img, crop_fraction=crop_fraction)))
    elif mode == "degraded":
        steps.append(transforms.Lambda(lambda img: harmonize(degrade_hires(img, degrade_all=True), crop_fraction=crop_fraction)))
    elif mode == "tightface":
        steps.append(transforms.Lambda(lambda img: _tightface_harmonize(img, crop_fraction=crop_fraction, crop_margin=crop_margin)))
    elif mode == "aligned":
        steps.append(transforms.Lambda(lambda img: detect_and_align_face(img, crop_margin=crop_margin, crop_fraction=crop_fraction)))
    elif mode != "raw":
        raise ValueError(f"Unknown preprocess_mode: {mode!r}")

    steps.extend([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(steps)


def build_train_transform(
    config: dict[str, Any],
    aug_preset: str = "full",
    align_faces: bool = False,
) -> transforms.Compose:
    """Build train-time augmentation transform without destructive blur.

    Presets:
      - 'baseline': harmonize + flip + rotation(10) + mild ColorJitter.
      - 'geom_photo': flip + RandomAffine + ColorJitter + Autocontrast + Sharpness.
      - 'domain': geom_photo + mild probabilistic downscale/JPEG/3x3 blur/grayscale.
      - 'full': domain + small-area post-normalization RandomErasing.
    """
    valid_presets = {"baseline", "geom_photo", "domain", "full"}
    if aug_preset not in valid_presets:
        raise ValueError(f"Unknown aug_preset: {aug_preset!r} (expected one of {sorted(valid_presets)})")

    crop_fraction = float(config.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(config.get("crop_margin", 0.10))
    size = int(config["image_size"])
    mean = tuple(float(v) for v in config["mean"])
    std = tuple(float(v) for v in config["std"])

    steps: list[Any] = []
    if align_faces:
        steps.append(transforms.Lambda(lambda img: detect_and_align_face(img, crop_margin=crop_margin, crop_fraction=crop_fraction)))
    else:
        steps.append(transforms.Lambda(lambda img: harmonize(img, crop_fraction=crop_fraction)))

    if aug_preset == "baseline":
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ])
    else:
        if aug_preset in {"domain", "full"}:
            steps.append(
                transforms.Lambda(
                    lambda img: degrade_hires(
                        img,
                        degrade_all=True,
                        downscale_prob=0.35,
                        min_scale=64,
                        jpeg_prob=0.35,
                        jpeg_quality=(40, 85),
                        blur_prob=0.15,
                        blur_kernels=(3,),
                        grayscale_prob=0.20,
                        noise_prob=0.25,
                        noise_std_range=(3.0, 8.0),
                    )
                )
            )
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.06, 0.06),
                scale=(0.90, 1.10),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
            transforms.RandomAutocontrast(p=0.2),
            transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
        ])

    steps.extend([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    if aug_preset == "full":
        steps.append(transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.5, 2.0), value=0))
    return transforms.Compose(steps)


def build_raw_post_transform(config: dict[str, Any]) -> transforms.Compose:
    """Build resize + ImageNet normalization transform for already-cropped/harmonized faces."""
    raw_cfg = dict(config)
    raw_cfg["preprocess_mode"] = "raw"
    return build_transform(raw_cfg)


def align_face_eyes(
    pil_img: Image.Image,
    left_eye: np.ndarray,
    right_eye: np.ndarray,
    out_size: int = 100,
    target_dx: float = 38.8,
    target_y: float = 36.4,
) -> Image.Image:
    """Similarity-align face horizontally from 2 eye landmarks into an out_size crop."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    rgb = np.asarray(pil_img)
    d = np.asarray(right_eye, dtype=np.float32) - np.asarray(left_eye, dtype=np.float32)
    dist = float(np.hypot(d[0], d[1]))
    if dist < 1e-3:
        return Image.fromarray(cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA))
    angle = float(np.degrees(np.arctan2(d[1], d[0])))
    scale = target_dx / dist
    mid = 0.5 * (np.asarray(left_eye, dtype=np.float32) + np.asarray(right_eye, dtype=np.float32))
    mat = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle, scale)
    mat[0, 2] += (out_size * 0.5) - float(mid[0])
    mat[1, 2] += target_y - float(mid[1])
    warped = cv2.warpAffine(rgb, mat, (out_size, out_size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def prepare_face_crop(
    pil_img: Image.Image,
    box: tuple[int, int, int, int] | None,
    crop_margin: float = 0.10,
    crop_fraction: float = 0.7593,
    eyes: tuple[np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """Align via 2 eye landmarks (if present) or crop box/center-crop fallback into a 100x100 RGB image."""
    if eyes is not None:
        return align_face_eyes(pil_img, eyes[0], eyes[1])
    if box is None:
        return harmonize(pil_img, crop_fraction=crop_fraction)
    return harmonize(crop_with_margin(pil_img, box, margin=crop_margin), crop_fraction=1.0)


def detect_and_align_face(
    pil_img: Image.Image,
    crop_margin: float = 0.10,
    crop_fraction: float = 0.7593,
) -> Image.Image:
    """Detect largest face with eyes and return aligned/harmonized 100x100 RGB crop."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    detections = detect_faces_with_eyes(np.asarray(pil_img))
    if not detections:
        box, eyes = None, None
    else:
        box, eyes = max(detections, key=lambda d: d[0][2] * d[0][3])
    return prepare_face_crop(pil_img, box, crop_margin=crop_margin, crop_fraction=crop_fraction, eyes=eyes)


def crop_to_tensor(
    pil_img: Image.Image,
    box: tuple[int, int, int, int] | None,
    post_transform: transforms.Compose,
    crop_margin: float = 0.10,
    crop_fraction: float = 0.7593,
    eyes: tuple[np.ndarray, np.ndarray] | None = None,
) -> torch.Tensor:
    """Align via 2 eye landmarks (if present) or crop box/center-crop fallback, then apply post_transform."""
    return post_transform(
        prepare_face_crop(pil_img, box, crop_margin=crop_margin, crop_fraction=crop_fraction, eyes=eyes)
    )


def open_webcam(index: int = 0) -> cv2.VideoCapture:
    """Open webcam with the OS-preferred backend (DSHOW on Windows, AVFoundation on macOS)."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        hint = (
            " Grant camera permission to your terminal/IDE in System Settings -> Privacy & Security -> Camera."
            if sys.platform == "darwin"
            else ""
        )
        raise RuntimeError(f"Could not open webcam (index {index}).{hint}")
    return cap


def preprocess_pil(image: Image.Image, transform: transforms.Compose) -> torch.Tensor:
    """Convert any PIL image to RGB and apply the preprocessing transform."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return transform(image)
