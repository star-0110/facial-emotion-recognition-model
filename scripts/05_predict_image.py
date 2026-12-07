import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import build_transform, crop_with_margin, detect_faces, harmonize
from src.model_loader import load_fer_models


def main() -> None:
    """Predict facial expression(s) on a single image file."""
    parser = argparse.ArgumentParser(description="Predict emotion on a single image.")
    parser.add_argument("image_path", type=Path, help="Path to input image.")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))

    raw_cfg = dict(cfg)
    raw_cfg["preprocess_mode"] = "raw"
    post_transform = build_transform(raw_cfg)

    pil_img = Image.open(args.image_path).convert("RGB")
    boxes = detect_faces(np.asarray(pil_img))
    if boxes:
        crops = [harmonize(crop_with_margin(pil_img, b, margin=0.15), crop_fraction=1.0) for b in boxes]
    else:
        print("No face detected; falling back to center-crop harmonize.")
        crops = [harmonize(pil_img, crop_fraction=crop_fraction)]

    backbone, head, head_meta = load_fer_models(cfg, out_dir)
    device = next(backbone.parameters()).device
    neu_id = names.index("neutral")
    neu_offset = float(cfg.get("neutral_logit_offset", 0.0))

    batch = torch.stack([post_transform(c) for c in crops]).to(device)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            emb = backbone(batch)
        emb = emb.float()
        if head_meta.get("l2_normalize", True):
            emb = F.normalize(emb, dim=1)
        logits = head(emb)
        logits[:, neu_id] += neu_offset
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    for idx, p in enumerate(probs):
        top = int(np.argmax(p))
        dist = {names[i]: round(float(p[i]), 3) for i in range(len(names))}
        print(f"Face {idx}: {names[top]} ({p[top]:.2%}) | {dist}")


if __name__ == "__main__":
    main()
