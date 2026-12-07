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


def load_head(head_path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load trained classifier head checkpoint and return (model, metadata_dict)."""
    ckpt = torch.load(str(Path(head_path).resolve()), map_location=device, weights_only=True)
    if ckpt["arch"] == "linear":
        head: torch.nn.Module = torch.nn.Linear(ckpt["in_dim"], ckpt["num_classes"])
    else:
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(ckpt["in_dim"]),
            torch.nn.Linear(ckpt["in_dim"], ckpt["hidden_dim"]),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(ckpt["hidden_dim"], ckpt["num_classes"]),
        )
    head.load_state_dict(ckpt["state_dict"])
    head.to(device).eval()
    head.requires_grad_(False)
    return head, ckpt


def load_fer_models(cfg: dict[str, Any], out_dir: Path) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    """Load backbone and head, preferring outputs/finetuned/best.pt if present."""
    backbone = load_backbone(cfg)
    device = next(backbone.parameters()).device
    ft_path = out_dir / "finetuned" / "best.pt"
    if ft_path.exists():
        ck = torch.load(str(ft_path.resolve()), map_location=device, weights_only=True)
        backbone.load_state_dict(ck["backbone_state_dict"])
        head_ckpt = {
            "arch": ck["arch"],
            "in_dim": ck["in_dim"],
            "hidden_dim": ck["hidden_dim"],
            "num_classes": ck["num_classes"],
            "l2_normalize": ck.get("l2_normalize", True),
            "state_dict": ck["head_state_dict"],
        }
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(head_ckpt["in_dim"]),
            torch.nn.Linear(head_ckpt["in_dim"], head_ckpt["hidden_dim"]),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(head_ckpt["hidden_dim"], head_ckpt["num_classes"]),
        ) if head_ckpt["arch"] != "linear" else torch.nn.Linear(head_ckpt["in_dim"], head_ckpt["num_classes"])
        head.load_state_dict(head_ckpt["state_dict"])
        head.to(device).eval()
        head.requires_grad_(False)
        print(f"Loaded fine-tuned model from {ft_path.name} (val_f1={ck.get('val_macro_f1')})")
        return backbone, head, head_ckpt

    head, head_meta = load_head(out_dir / "head" / "best.pt", device)
    return backbone, head, head_meta
