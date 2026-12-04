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

from src.data.preprocess import build_transform, crop_with_margin, detect_largest_face, harmonize
from src.model_loader import load_backbone


def main() -> None:
    """Detect faces, harmonize, and extract embeddings on data/webcam_eval/."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["outputs_dir"]
    names: list[str] = json.loads((out_dir / "label_map.json").read_text(encoding="utf-8"))["names"]
    eval_dir = PROJECT_ROOT / "data" / "webcam_eval"
    crop_fraction = float(cfg.get("harmonize_crop_fraction", 0.7593))

    # Build resize+normalize part of transform after explicit face crop + harmonize
    raw_cfg = dict(cfg)
    raw_cfg["preprocess_mode"] = "raw"
    post_transform = build_transform(raw_cfg)

    samples: list[tuple[Path, int]] = []
    per_class_counts: dict[str, int] = {}
    for cls_idx, name in enumerate(names):
        folder = eval_dir / name
        imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if folder.exists() else []
        per_class_counts[name] = len(imgs)
        for p in imgs:
            samples.append((p, cls_idx))

    print("Per-class webcam_eval counts:", per_class_counts)
    if not samples:
        print("No images found in data/webcam_eval/. Capture images with scripts/capture_webcam_eval.py first.")
        return

    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    no_face_count = 0

    for img_path, cls_idx in samples:
        pil_img = Image.open(img_path).convert("RGB")
        box = detect_largest_face(np.asarray(pil_img))
        if box is None:
            no_face_count += 1
            cropped = pil_img
            harm = harmonize(cropped, crop_fraction=crop_fraction)
        else:
            cropped = crop_with_margin(pil_img, box, margin=0.10)
            harm = harmonize(cropped, crop_fraction=1.0)
        tensors.append(post_transform(harm))
        labels.append(cls_idx)

    print(f"Total images: {len(samples)}, frames with no face detected: {no_face_count}")

    model = load_backbone(cfg)
    device = next(model.parameters()).device
    batch_size = int(cfg["batch_size"])
    emb_parts: list[np.ndarray] = []

    with torch.inference_mode():
        for s in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[s : s + batch_size]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(batch)
            emb_parts.append(out.float().cpu().numpy())

    embeddings = np.concatenate(emb_parts, axis=0)
    labels_arr = np.array(labels, dtype=np.int64)
    print(f"Extracted webcam_eval embeddings: shape={embeddings.shape}, labels={labels_arr.shape}")

    # Placeholder for Phase 4 classifier head predictions:
    # head = load_head(out_dir / "head/best.pt")
    # logits = head(torch.from_numpy(embeddings).to(device))
    # preds = logits.argmax(dim=1).cpu().numpy()
    print("Head predictions: [Phase 4 placeholder — train head first]")


if __name__ == "__main__":
    main()
