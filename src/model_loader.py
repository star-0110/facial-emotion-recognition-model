from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def resolve_device(requested: str = "auto") -> torch.device:
    """Return requested accelerator (cuda or mps) if available, otherwise CPU."""
    req = (requested or "auto").lower()
    if req == "cpu":
        return torch.device("cpu")
    if req in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if req in ("auto", "cuda", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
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


def build_head(
    arch: str,
    in_dim: int = 1024,
    hidden_dim: int = 256,
    num_classes: int = 7,
    dropout: float = 0.3,
) -> torch.nn.Module:
    """Build either a linear probe or a small MLP classifier head."""
    if arch == "linear":
        return torch.nn.Linear(in_dim, num_classes)
    if arch == "mlp":
        return torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim),
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, num_classes),
        )
    raise ValueError(f"Unknown head arch: {arch!r}")


def _head_from_meta(meta: dict[str, Any], state_dict: dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Instantiate and load a classifier head from checkpoint metadata."""
    head = build_head(
        arch=meta["arch"],
        in_dim=int(meta["in_dim"]),
        hidden_dim=int(meta.get("hidden_dim", 256)),
        num_classes=int(meta["num_classes"]),
        dropout=float(meta.get("dropout", 0.3)),
    )
    head.load_state_dict(state_dict)
    head.to(device).eval()
    head.requires_grad_(False)
    return head


def load_head(head_path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load trained classifier head checkpoint and return (model, metadata_dict)."""
    ckpt = torch.load(str(Path(head_path).resolve()), map_location=device, weights_only=True)
    head = _head_from_meta(ckpt, ckpt["state_dict"], device)
    return head, ckpt


def load_fer_models(cfg: dict[str, Any], out_dir: Path) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    """Load backbone and head, preferring outputs/finetuned/best.pt if present."""
    backbone = load_backbone(cfg)
    device = next(backbone.parameters()).device
    ft_path = out_dir / "finetuned" / "best.pt"
    if ft_path.exists():
        ck = torch.load(str(ft_path.resolve()), map_location=device, weights_only=True)
        backbone.load_state_dict(ck["backbone_state_dict"])
        head = _head_from_meta(ck, ck["head_state_dict"], device)
        print(f"Loaded fine-tuned model from {ft_path.name} (val_f1={ck.get('val_macro_f1')})")
        return backbone, head, ck

    head, head_meta = load_head(out_dir / "head" / "best.pt", device)
    return backbone, head, head_meta


def forward_logits_batch(
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    batch: torch.Tensor,
    l2_norm: bool = True,
) -> np.ndarray:
    """Run backbone + head forward pass with CUDA fp16 autocast and return raw logits."""
    device = next(backbone.parameters()).device
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            emb = backbone(batch.to(device))
        emb = emb.float()
        if l2_norm:
            emb = F.normalize(emb, dim=1)
        return head(emb).cpu().numpy()


def get_logit_bias_vector(cfg: dict[str, Any], names: list[str]) -> np.ndarray:
    """Build per-class logit bias vector from config['logit_bias'] or neutral_logit_offset."""
    bias = np.zeros(len(names), dtype=np.float32)
    bias_map = cfg.get("logit_bias")
    if isinstance(bias_map, dict):
        for i, name in enumerate(names):
            bias[i] = float(bias_map.get(name, 0.0))
    elif "neutral_logit_offset" in cfg and "neutral" in names:
        bias[names.index("neutral")] = float(cfg["neutral_logit_offset"])
    return bias


def predict_probs_batch(
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    batch: torch.Tensor,
    l2_norm: bool = True,
    logit_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Run backbone + head forward pass and return softmax probabilities."""
    logits = forward_logits_batch(backbone, head, batch, l2_norm=l2_norm)
    if logit_bias is not None:
        logits = logits + logit_bias[None, :]
    return torch.softmax(torch.from_numpy(logits), dim=1).numpy()
