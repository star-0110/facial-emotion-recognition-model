from pathlib import Path
import sys
from typing import Any

import torch


def resolve_device(requested: str = "cuda") -> torch.device:
    """Return CUDA device if requested and available, otherwise CPU."""
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_backbone(config: dict[str, Any]) -> torch.nn.Module:
    """Build local DINOv3 ConvNeXt-Base, load local weights once, and freeze."""
    repo_dir = Path(config["dinov3_repo"]).resolve()
    weights_path = Path(config["weights_path"]).resolve()
    entry = config.get("model_entry", "dinov3_convnext_base")

    # Import dinov3.hub.backbones directly; hubconf.py eagerly imports segmentors (needs torchmetrics).
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from dinov3.hub import backbones

    model = getattr(backbones, entry)(pretrained=False)

    state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded {len(state_dict)} keys from {weights_path.name}")
    print(f"Missing keys ({len(incompatible.missing_keys)}): {incompatible.missing_keys}")
    print(f"Unexpected keys ({len(incompatible.unexpected_keys)}): {incompatible.unexpected_keys}")
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("Checkpoint key mismatch detected; aborting.")

    model.eval()
    model.requires_grad_(False)
    device = resolve_device(config.get("device", "cuda"))
    return model.to(device)
