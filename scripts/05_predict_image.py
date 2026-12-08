import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_raw_post_transform, crop_to_tensor, detect_faces_with_eyes
from src.model_loader import get_logit_bias_vector, load_fer_models, predict_probs_batch


def main() -> None:
    """Predict facial expression(s) on a single image file."""
    parser = argparse.ArgumentParser(description="Predict emotion on a single image.")
    parser.add_argument("image_path", type=Path, help="Path to input image.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))
    crop_margin = float(cfg.get("crop_margin", 0.15))
    post_transform = build_raw_post_transform(cfg)

    pil_img = Image.open(args.image_path).convert("RGB")
    detections = detect_faces_with_eyes(np.asarray(pil_img))
    if detections:
        tensors = [
            crop_to_tensor(pil_img, b, post_transform, crop_margin=crop_margin, crop_fraction=crop_fraction, eyes=eyes)
            for b, eyes in detections
        ]
    else:
        print("No face detected; falling back to center-crop harmonize.")
        tensors = [crop_to_tensor(pil_img, None, post_transform, crop_margin=crop_margin, crop_fraction=crop_fraction)]

    backbone, head, head_meta = load_fer_models(cfg, out_dir)
    logit_bias = get_logit_bias_vector(cfg, names)

    batch = torch.stack(tensors)
    probs = predict_probs_batch(
        backbone,
        head,
        batch,
        l2_norm=bool(head_meta.get("l2_normalize", True)),
        logit_bias=logit_bias,
    )

    for idx, p in enumerate(probs):
        top = int(np.argmax(p))
        dist = {names[i]: round(float(p[i]), 3) for i in range(len(names))}
        print(f"Face {idx}: {names[top]} ({p[top]:.2%}) | {dist}")


if __name__ == "__main__":
    main()
