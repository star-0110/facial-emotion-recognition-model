from pathlib import Path
import sys
import time

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import load_backbone


def _bench_forward(model: torch.nn.Module, x: torch.Tensor, use_fp16: bool) -> tuple[torch.Tensor, float, float]:
    """Run one warmup + timed forward pass; return output, elapsed ms, peak VRAM MB."""
    device = x.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return out, elapsed_ms, peak_mb


def main() -> None:
    """Verify backbone weights, output shapes, fp32/fp16 timings, and feature match."""
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    torch.manual_seed(int(config["seed"]))
    model = load_backbone(config)
    device = next(model.parameters()).device
    size = int(config["image_size"])
    print(f"Model device: {device}")

    for bs in (1, 8):
        x = torch.randn(bs, 3, size, size, device=device)
        out_fp32, ms_fp32, mem_fp32 = _bench_forward(model, x, use_fp16=False)
        assert out_fp32.shape == (bs, 1024), f"Unexpected shape: {out_fp32.shape}"
        assert not torch.isnan(out_fp32).any(), "NaN in fp32 output"

        with torch.inference_mode():
            feats = model.forward_features(x)
        assert isinstance(feats, dict), f"Expected dict, got {type(feats)}"
        assert torch.allclose(out_fp32, feats["x_norm_clstoken"], atol=1e-5), "model(x) != x_norm_clstoken"
        print(f"Batch {bs} fp32: shape={tuple(out_fp32.shape)}, dtype={out_fp32.dtype}, {ms_fp32:.2f} ms, peak_vram={mem_fp32:.1f} MB")

        if device.type == "cuda":
            out_fp16, ms_fp16, mem_fp16 = _bench_forward(model, x, use_fp16=True)
            assert not torch.isnan(out_fp16).any(), "NaN in fp16 output"
            print(f"Batch {bs} fp16: shape={tuple(out_fp16.shape)}, dtype={out_fp16.dtype}, {ms_fp16:.2f} ms, peak_vram={mem_fp16:.1f} MB")


if __name__ == "__main__":
    main()
