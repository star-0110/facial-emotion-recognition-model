# Multi-Stage DINOv3 ConvNeXt-Base Attention Heads & Classifier Designs for FER

**Ticket:** [#10 — Research: Multi-stage ConvNeXt attention heads and classifier designs for FER](https://github.com/star-0110/facial-emotion-recognition-model/issues/10)  
**Downstream Consumer:** [#15 — Decide Stage 3+4 attention head, unfreezing, and checkpoint contract](https://github.com/star-0110/facial-emotion-recognition-model/issues/15)  
**Target Backbone:** `dinov3_convnext_base` (`dims=[128, 256, 512, 1024]`, `depths=[3, 3, 27, 3]`, 87.57M params, 15.35 GMACs at `224×224`)  
**Target Deployment Constraint:** Live webcam inference (`app/live_fer.py`, batch size $B=1$–$2$) on RTX 4070 Ti / Ada Lovelace laptop GPU with **<10% head latency overhead**, preserving CUDA/MPS/CPU portability and improving minority-class recall (RAF-DB Fear $N=285$, Disgust $N=715$) and OOD webcam generalization.

---

## Executive Summary & Recommendations for Ticket #15

1. **Multi-Stage Feature Extraction (`ConvNeXt.get_intermediate_layers`)**: Use `backbone.get_intermediate_layers(x, n=[2, 3], reshape=True, norm=True)` (ascending indices only; `patch_size` is `None` in `dinov3_convnext_base`, so Stage 3 stays `512×14×14` and Stage 4 stays `1024×7×7`). Because `self.norms` is `[Identity, Identity, Identity, self.norm]`, **Stage 3 is completely unnormalized** while Stage 4 passes through `self.norm` (`LayerNorm(1024, eps=1e-6)`). Add a dedicated **per-pixel channels-first `LayerNorm2d(512)`** (not `GroupNorm(1, 512)`, which normalizes across `(C, H, W)`!) inside the head for Stage 3 before any attention or pooling.
2. **Unfreezing & Fine-Tuning Schedule**: **Unfreeze both `downsample_layers.3` (`2.10M` params) and `downsample_layers.2` (`0.53M` params)** alongside `stages.2`, `stages.3`, and `norm` (moving unfrozen capacity from `94.52%` to `97.52%`), keeping `downsample_layers.{0,1}` and `stages.{0,1}` frozen. Adopt official ConvNeXt 12-group **layer-wise LR decay (LLRD, decay `0.75–0.85`)**, **LP-FT head warmup** (1–2 epochs frozen backbone before unfreezing), **zero weight decay** on 1D/bias/norm/LayerScale-`gamma`/temperature tensors, **stochastic depth (`drop_path_rate=0.1–0.2`)** injected post-load (since `dinov3_convnext_base()` hardcodes `drop_path_rate=0`), linear LR warmup, and `clip_grad_norm_(max_norm=1.0)`.
3. **Option B Lightweight Head Selection (Drop `SE+CBAM` Redundancy & Guard GeM)**:
   - **Drop separate `SE(r=16)` before `CBAM(r=16)`**: CBAM's Channel Attention Module is a strict superset of SE (Woo et al., 2018, Table 1); stacking both doubles channel-attention parameters (+165.5k) and applies double sigmoid damping ($\approx 0.25\times$ at init). Wrap CBAM in a **residual skip** (`F + alpha * CBAM(F)` or `F + CBAM(F)`) since it sits *outside* ConvNeXt residual blocks.
   - **Primary Option B candidate (lowest overfitting risk & latency)**: `LayerNorm2d(512)` on Stage 3 → **Residual `CBAM(r=16, k=7)`** on Stage 3 & Stage 4 → **`GAP + GMP`** (`3072-d`) → **`Dropout(0.4)` → Scaled Cosine Classifier (`3072→7`)** — **188,197 params** (29% *smaller* than our current 266,247-param MLP!), **0.0024% of backbone MACs**, **~3–5% eager $B=1$ latency overhead**.
   - **Secondary Option B candidate (spatial interpretability / occlusion focus)**: Replace `GAP+GMP` with **Gated Attention Pooling (`D=64`)** (Ilse et al., 2018) → `1536-d` → `Dropout(0.4)` → Scaled Cosine (`1536→7`) — **374,439 params**, **0.13% of backbone MACs**, **~4–7% eager $B=1$ latency overhead**.
   - **Do NOT use naive clamped `GeM` on raw LayerNorm'd ConvNeXt outputs**: Radenović et al. (2019) assumed post-ReLU non-negative activations; ConvNeXt Stage 3/4 features are zero-mean signed (~50% negative), so `x.clamp(min=1e-6).pow(p)` silently destroys half the representation.
4. **Classifier & Removal of `F.normalize -> LayerNorm`**: Replace `Dropout -> MLP` and external `F.normalize(emb)` with a **Scaled Cosine Classifier** (`Dropout(0.3–0.4) -> F.normalize -> s * cos(theta)`, learnable $s = \exp(t)$ initialized at $s_0 \approx 12\text{–}15$, clamped to $[2, 50]$, `wd=0.0`, no angular margin by default; optional Sub-center Cosine $K=3$ as a controlled ablation). Our current pipeline executes **`backbone.norm (LayerNorm) -> F.normalize -> head.LayerNorm`**, which mathematically cancels L2 normalization (scale invariance of LayerNorm), inflates PyTorch `LayerNorm`'s `eps=1e-5` by **$1024\times$** relative to feature variance, and projects out radial gradients during end-to-end fine-tuning.

---

## 1. Exact Behavior of `ConvNeXt.get_intermediate_layers` on `dinov3_convnext_base`

All findings in this section are verified directly against our read-only local DINOv3 implementation: [`dinov3 source code/dinov3/models/convnext.py`](../../dinov3%20source%20code/dinov3/models/convnext.py), [`dinov3 source code/dinov3/hub/backbones.py`](../../dinov3%20source%20code/dinov3/hub/backbones.py), and Meta's downstream adapters in [`dinov3/eval/detection/models/backbone.py`](../../dinov3%20source%20code/dinov3/eval/detection/models/backbone.py) and [`dinov3/eval/depth/models/encoder.py`](../../dinov3%20source%20code/dinov3/eval/depth/models/encoder.py).

### 1.1 Stage Geometry, Indexing, and `patch_size=None`

In `dinov3_convnext_base()` (`dinov3/hub/backbones.py:555-582`), the factory instantiates `ConvNeXt` with `depths=[3, 3, 27, 3]`, `dims=[128, 256, 512, 1024]`, `drop_path_rate=0`, `layer_scale_init_value=1e-6`, and omits `patch_size` (defaulting to `self.patch_size = None` in `convnext.py:147, 196`).

Unlike ViT backbones where `n` indexes individual transformer blocks, `ConvNeXt` sets `self.n_blocks = len(self.downsample_layers) = 4` (`convnext.py:189`). In `_get_intermediate_layers(x, n)` (`convnext.py:254-279`), the loop iterates over `i in range(4)` executing `downsample_layers[i]` then `stages[i]`:

| Stage Index `i` | Semantic Name | Modules Run | Output Shape (`224×224` input) | Spatial Tokens ($HW$) | `self.norms[i]` |
| :---: | :--- | :--- | :---: | :---: | :--- |
| `0` | Stage 1 | `downsample_layers[0]` (4×4 s4 + LN) → `stages[0]` (×3) | `(B, 128, 56, 56)` | 3,136 | `nn.Identity()` |
| `1` | Stage 2 | `downsample_layers[1]` (LN + 2×2 s2) → `stages[1]` (×3) | `(B, 256, 28, 28)` | 784 | `nn.Identity()` |
| **`2`** | **Stage 3** | `downsample_layers[2]` (LN + 2×2 s2) → `stages[2]` (×27) | **`(B, 512, 14, 14)`** | **196** | **`nn.Identity()`** |
| **`3`** | **Stage 4** | `downsample_layers[3]` (LN + 2×2 s2) → `stages[3]` (×3) | **`(B, 1024, 7, 7)`** | **49** | **`self.norm` (`LayerNorm(1024, eps=1e-6)`)** |

**Key code-verified behaviors & gotchas:**
1. **No bilinear resizing (`patch_size is None`)**: Lines `264-271` of `convnext.py` only call `F.interpolate(..., size=(h // self.patch_size, w // self.patch_size))` when `self.patch_size is not None` (which Meta used during distillation in `dinov3/configs/train/distillation_convnext/convnext_base_p16.yaml:15` to match ViT-7B's `14×14` grid). Because `dinov3_convnext_base()` leaves `self.patch_size = None`, Stage 3 remains native `14×14` and Stage 4 remains native `7×7`. Implementation should still `assert backbone.patch_size is None`.
2. **Ascending-order bug on sequence `n`**: `_get_intermediate_layers` iterates `for i in range(4): if i in blocks_to_take: output.append(...)` (`convnext.py:258-261`), always emitting outputs in ascending stage order `[Stage 3, Stage 4]`. However, `get_intermediate_layers` builds `norms = [self.norms[i] for i in n]` (`convnext.py:296`) in caller-supplied order. Passing `n=[3, 2]` would apply `LayerNorm(1024)` to the `512`-channel Stage 3 tensor and crash. Always pass `n=[2, 3]` (or equivalently `n=2`, since `range(4-2, 4) == [2, 3]`).
3. **Return signature**: With `return_class_token=False` (default), returns `(feat_s3, feat_s4)` where `feat_s3` is `(B, 512, 14, 14)` and `feat_s4` is `(B, 1024, 7, 7)` when `reshape=True`. With `return_class_token=True`, returns `((feat_s3, cls_s3), (feat_s4, cls_s4))`, where `cls_s3 = feat_s3_raw.mean([-2, -1])` and `cls_s4 = self.norm(feat_s4_raw.mean([-2, -1]))`.

### 1.2 The `self.norms` Quirk (`norm=True` vs. `norm=False`)

Lines `182` and `193-194` of `convnext.py` construct:

```python
self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # LayerNorm(1024)
self.norms = nn.ModuleList([nn.Identity() for i in range(3)])
self.norms.append(self.norm)  # shared reference to self.norm
```

This creates three important architectural consequences when calling `get_intermediate_layers(x, n=[2, 3], reshape=True, norm=...)`:

| Setting | Stage 3 (`512×14×14`) | Stage 4 (`1024×7×7`) | Side Effects |
| :--- | :--- | :--- | :--- |
| **`norm=True`** (default) | **Unnormalized** raw residual output of `stages[2][-1]` (passed through `nn.Identity()` after a wasted flatten→permute→reshape→contiguous copy at `convnext.py:300-307`) | **Normalized per spatial token** across `C=1024` by `self.norm` (`LayerNorm(1024, eps=1e-6)`) | Matches DINOv3's pretrained dense `x_norm_patchtokens` statistics; keeps `self.norm` in the autograd graph. **Stage 3 and Stage 4 have mismatched scales!** |
| **`norm=False`** | **Unnormalized** raw residual output of `stages[2][-1]` | **Unnormalized** raw residual output of `stages[3][-1]` | **`self.norm` is never called** → receives zero gradients (causes unused-parameter failure under DDP if unfrozen and discards pretrained `self.norm` affine weights). |

**Two subtle mathematical traps to flag for #15:**
1. **Non-commutativity of `GAP` and `LayerNorm`**: In `ConvNeXt.forward()` (`convnext.py:230-234`), `x_norm_clstoken` is `self.norm(GAP(Stage4_raw))`. By contrast, applying GAP to `get_intermediate_layers(..., norm=True)` yields `GAP(self.norm(Stage4_raw))`. Because per-token `LayerNorm` divides each of the 49 spatial tokens by its own standard deviation $\sigma_{h,w}$, `GAP(LayerNorm(X)) != LayerNorm(GAP(X))`. This is expected and desirable for spatial attention heads (which operate on dense patch tokens matching DINOv3's iBOT/Gram-anchored dense features; Siméoni et al., 2025), but means a legacy Stage-4 `x_norm_clstoken` checkpoint is **not** drop-in numerically identical to pooling `get_intermediate_layers(..., norm=True)` unless `return_class_token=True` is explicitly used for the legacy path.
2. **How to normalize Stage 3 properly (and the `GroupNorm(1, C)` trap)**:
   - In `ConvNeXt`, the normalization for Stage 3's raw residual output normally lives inside `downsample_layers[3][0]`, which is `LayerNorm(512, eps=1e-6, data_format="channels_first")` (`convnext.py:163-166`) — executed *after* `_get_intermediate_layers` captures Stage 3 (`convnext.py:259-263`).
   - Meta's own DINOv3 detection adapter (`dinov3/eval/detection/models/backbone.py:69-78`) explicitly adds a dedicated per-stage `LayerNorm2D(embed_dim)` after `get_intermediate_layers(..., reshape=True)`.
   - **Do NOT substitute `nn.GroupNorm(1, 512)` thinking it equals channels-first `LayerNorm(512)`**: PyTorch's `GroupNorm(1, C)` computes mean and variance jointly over `(C, H, W)` (all 196 spatial locations mixed together), whereas ConvNeXt's `LayerNorm(512, data_format="channels_first")` (`convnext.py:113-118`) and `self.norm` normalize strictly across `dim=1` (`C`) independently at each spatial location `(h, w)`.
   - **Recommended normalization**: Call `get_intermediate_layers(x, n=[2, 3], reshape=True, norm=True)` and apply a head-owned per-pixel `LayerNorm2d(512, eps=1e-6)` (implemented via `.float()` or `permute → F.layer_norm → permute` so PyTorch AMP promotes it to FP32, avoiding FP16 variance precision loss in ConvNeXt's custom channels-first branch) to Stage 3. Optionally, its `(weight, bias)` can be warm-start-cloned from pretrained `backbone.downsample_layers[3][0]` at initialization while remaining decoupled during training.

---

## 2. Unfreezing `downsample_layers.{2,3}` & Fine-Tuning Optimization Best Practices

### 2.1 Exact Parameter Breakdown of `dinov3_convnext_base`

Computed directly from `convnext.py:56-69, 156-182` (`dims=[128, 256, 512, 1024]`, `depths=[3, 3, 27, 3]`):

| Module | Structure | Exact Parameters | Share of Backbone | Current `04b` Status | Recommended Status |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `downsample_layers.0` | `Conv2d(3→128, k=4, s=4)` + `LN(128)` | 6,528 | 0.01% | Frozen | **Frozen** |
| `stages.0` (×3) | 3 × ConvNeXt Block (`C=128`) | 415,488 | 0.47% | Frozen | **Frozen** |
| `downsample_layers.1` | `LN(128)` + `Conv2d(128→256, k=2, s=2)` | 131,584 | 0.15% | Frozen | **Frozen** |
| `stages.1` (×3) | 3 × ConvNeXt Block (`C=256`) | 1,617,408 | 1.85% | Frozen | **Frozen** |
| **`downsample_layers.2`** | `LN(256)` + `Conv2d(256→512, k=2, s=2)` | **525,312** | **0.60%** | Frozen | **Unfreeze** (lowest LR group) |
| `stages.2` (×27) | 27 × ConvNeXt Block (`C=512`) | 57,424,896 | 65.58% | Unfrozen | **Unfreeze** (LLRD groups 3–11) |
| **`downsample_layers.3`** | `LN(512)` + `Conv2d(512→1024, k=2, s=2)` | **2,099,200** | **2.40%** | Frozen | **Unfreeze** (Stage 4 LR group) |
| `stages.3` (×3) | 3 × ConvNeXt Block (`C=1024`) | 25,344,000 | 28.94% | Unfrozen | **Unfreeze** (LLRD group 12) |
| `norm` | `nn.LayerNorm(1024, eps=1e-6)` | 2,048 | 0.002% | Unfrozen | **Unfreeze** (LLRD group 13 / Stage 4) |
| **Total Backbone** | — | **87,566,464** | **100.00%** | **94.52% unfrozen** | **97.52% unfrozen (+2.62M)** |

### 2.2 Why Both `downsample_layers.3` and `downsample_layers.2` Should Be Unfrozen

1. **Architectural role (Liu et al., CVPR 2022, Section 2.4 — *"Separate downsampling layers"*)**: ConvNeXt replaced ResNet's in-block stride-2 downsampling with standalone `LayerNorm + 2×2 stride-2 Conv` transitions between stages; Liu et al. explicitly showed that removing the `LayerNorm` before each downsampling conv caused **training divergence**, proving these layers actively govern cross-stage feature normalization and channel-mixing stability.
2. **Sandwiched bottleneck on `downsample_layers.3`**: In `scripts/04b_finetune_backbone.py:143-145`, `stages.2` (57.4M params) and `stages.3` (25.3M params) are both unfrozen while `downsample_layers.3` (`2.10M` params) sits **frozen right between them**. As `stages.2` adapts to facial action units (brow furrows, eye widening, nasolabial folds), its output distribution shifts, yet a frozen `downsample_layers.3` forces those adapted features through rigid DINOv3 pretraining `LayerNorm(512)` affine scales and a fixed `512→1024` spatial-mixing kernel. Unfreezing `downsample_layers.3` removes this bottleneck cleanly.
3. **Clean interface on `downsample_layers.2`**: `downsample_layers.2` (`0.53M` params, only 0.60% of the backbone) bridges frozen universal low-level edge/texture features (`stages.0` + `stages.1`, `2.17M` params = 2.48%) into the 27 unfrozen blocks of `stages.2`. Unfreezing it at the lowest unfrozen LR lets Stage 3 adapt how it composes frozen low-level edges into mid-level facial parts without corrupting early stem filters.
4. **Alignment with official Meta ConvNeXt layer grouping**: In `facebookresearch/ConvNeXt/optim_factory.py` (`get_num_layer_for_convnext`, adapted from BEiT; Bao et al., ICLR 2022), Meta explicitly pairs each downsampling layer with its downstream stage rather than isolating it:
   - `downsample_layers.0` → `layer_id = 0` (frozen)
   - `downsample_layers.1`, `stages.1.*` → `layer_id = 2` (frozen)
   - **`downsample_layers.2`**, `stages.2.{0..2}` → **`layer_id = 3`**
   - `stages.2.{3..26}` → **`layer_id = 3 + block_id // 3`** (groups `4..11`, 3 blocks per group across the 27 blocks!)
   - **`downsample_layers.3`**, `stages.3.{0..2}` → **`layer_id = 12`**
   - `norm` + head → `layer_id = 13` (head gets separate higher LR)

### 2.3 Optimization Best Practices & Four Concrete Gaps in Current `04b_finetune_backbone.py`

Auditing `scripts/04b_finetune_backbone.py:137-201` against primary sources (`facebookresearch/ConvNeXt/TRAINING.md`, `facebookresearch/ConvNeXt/optim_factory.py`, `dinov3/train/param_groups.py`, `dinov3/configs/train/distillation_convnext/convnext_base_p16.yaml`, and Kumar et al., ICLR 2022) reveals **four high-impact gaps** to fix in v2:

| Optimization Lever | Current `04b_finetune_backbone.py` | Primary-Source Best Practice | Why It Matters on ~16k–47k FER + OOD Webcam |
| :--- | :--- | :--- | :--- |
| **1. Layer-Wise LR Decay (LLRD)** | Flat `7e-6` across all 27 blocks of `stages.2`; `1e-5` on `stages.3`+`norm`; `3e-4` on head | ConvNeXt 12-group LLRD (`optim_factory.py`) with decay $\lambda \in [0.75, 0.85]$ across groups `3..12` (e.g. `stages.3`+`ds.3`+`norm` at `2e-5`–`3e-5`, decaying by $\lambda^{12-\ell}$ down to `~3e-6`–`5e-6` at `ds.2`+`stages.2.0..2`; head at `3e-4`–`5e-4`) | `stages.2` alone is **65.6% of the model** (27 blocks). Decaying LR across its 9 3-block groups prevents early mid-level facial geometry blocks from drifting while letting deeper blocks specialize in expressions. |
| **2. LP-FT Head Warmup** | Warm-started from Stage-1 `outputs/head/best.pt` (only works for Stage-4 GAP MLP) | **LP-FT** (Kumar et al., ICLR 2022, arXiv:2202.10054): train **only the new multi-stage head for 1–2 epochs** with backbone frozen (`lr=1e-3`, `wd=1e-2`), *then* unfreeze `ds.{2,3}`+`stages.{2,3}`+`norm` with LLRD | A new multi-stage attention head starts randomly initialized and cannot load `outputs/head/best.pt`. Kumar et al. prove that jointly fine-tuning from a random head distorts pretrained features and drops OOD accuracy by ~7–10% — directly endangering our `data/webcam_eval/` gate. |
| **3. Weight Decay Exclusions** | Uniform `weight_decay=1e-2` on **all** parameters (`04b:164`) | **`weight_decay=0.0`** on all 1D parameters, `.bias`, `norm`, LayerScale `gamma`, and cosine `logit_scale` (`facebookresearch/ConvNeXt/optim_factory.py`; `dinov3/train/param_groups.py:98-100`); `wd=0.01–0.05` on 2D+ conv/linear weights | ConvNeXt blocks rely on small learned LayerScale `gamma` (init `1e-6`, `convnext.py:64-68`). Applying AdamW weight decay to `gamma` shrinks residual branches toward zero; decaying `logit_scale` suppresses classifier sharpness. |
| **4. Stochastic Depth (`drop_path`), Warmup & Grad Clipping** | `drop_path_rate=0.0` (hardcoded in `dinov3/hub/backbones.py:574`!), 0 warmup, epoch-stepped cosine over 8 epochs, **no gradient clipping** | Inject **`drop_path_rate=0.1–0.2`** (ConvNeXt `TRAINING.md` uses `0.2` for ConvNeXt-B @ 224) post-load into `stages.{2,3}` blocks; **per-step** cosine schedule with **5–10% linear warmup**; `scaler.unscale_(optimizer)` + **`clip_grad_norm_(max_norm=1.0)`** (`convnext_base_p16.yaml:20` uses `3.0`, tighter `1.0` preferred for small-batch FER) | **Critical DINOv3 code gotcha**: `dinov3_convnext_base()` hardcodes `drop_path_rate=0` in `backbones.py:574` before `**kwargs`, so passing `drop_path_rate=0.2` via kwargs raises `TypeError: got multiple values`. Must either instantiate `ConvNeXt` directly or replace `block.drop_path = DropPath(p)` on `stages.{2,3}` post-load (without editing read-only `dinov3 source code`). |

**Batch size & schedule note for ~16k–47k FER images:** With `batch_size=32` (or `16` × `grad_accum=2`), 16k images = ~500 steps/epoch and 47k merged images = ~1,470 steps/epoch. Running **1–2 epochs head-only warmup** followed by **10–12 epochs** end-to-end (early stopping on macro-F1 / `excl_neutral_macro_f1`, patience 3–4, per-step linear warmup over 0.5–1.0 epoch then cosine decay to `1e-6`) provides smooth optimization without memorizing RAF-DB's 285 Fear images. (Also note ConvNeXt `TRAINING.md` uses `weight_decay=1e-8` only when fine-tuning 1.28M ImageNet-1K images from ImageNet-22K; on small noisy FER datasets of 16k–47k images, moderate `wd=0.01–0.05` on 2D+ weights + `drop_path=0.15–0.20` + `Dropout(0.3–0.4)` is safer against overfitting.)

---

## 3. Option B Lightweight Multi-Stage Attention & Pooling Comparison

### 3.1 Context: What Transfers from EARS-Net (Bagga & Makwana, 2026) and Attention Literature

In 2026, Sunny Bagga & Hemant Makwana published hybrid FER architectures (*"Facial Expression Recognition System Using a Hybrid CNN and LSTM Model"*, IJETT vol. 74 no. 1, pp. 317–332, DOI `10.14445/22315381/IJETT-V74I1P125`; and *"Improving Facial Expression Recognition with Generative Adversarial Networks and Hybrid Deep Learning Architectures"*, *Results in Engineering*, 2026 — verified from publisher/index metadata and abstracts; full paywalled article text was not accessible). Their **EARS-Net** (*Efficient Attention-Residual Sequential Network*) combines a pretrained CNN backbone (EfficientNet-B0), dual channel/spatial attention with residual connections, sequential LSTM modeling, and GAN-based oversampling.

As established in our Wayfinder scope (#9), EARS-Net's heavy components (**ACGAN synthetic faces** and **BiLSTM/sequential stacks**) are mismatched to static single-frame DINOv3 ConvNeXt-Base FER and add severe minority-class overfitting risk. What *does* transfer cleanly is **lightweight dual channel+spatial attention over multi-stage convolutional maps** so the head focuses on discriminative Facial Action Units (eyes/brows/nose/mouth) at Stage 3 (`14×14` higher spatial fidelity) and global expression semantics at Stage 4 (`7×7`).

### 3.2 Critical Architectural Findings per Building Block

#### A. Why `SE(r=16) + CBAM(r=16)` in Series Is Redundant (and Why CBAM Needs a Residual Skip)
- **SE-Net** (Hu et al., CVPR 2018, arXiv:1709.01507): Computes channel gates via `GAP → FC(C → C/r) → ReLU → FC(C/r → C) → Sigmoid`, with default $r=16$. Parameters (with bias): **33,312** on Stage 3 ($C=512$) and **132,160** on Stage 4 ($C=1024$) = **165,472 total**.
- **CBAM** (Woo et al., ECCV 2018, arXiv:1807.06521): Applies sequential **Channel Attention Module (CAM)** then **Spatial Attention Module (SAM)**:
  $$M_c(F) = \sigma\bigl(\text{MLP}(\text{GAP}(F)) + \text{MLP}(\text{GMP}(F))\bigr), \quad F' = M_c(F) \otimes F$$
  $$M_s(F') = \sigma\bigl(\text{Conv}_{7\times 7}([\text{AvgPool}_c(F'); \text{MaxPool}_c(F')])\bigr), \quad F'' = M_s(F') \otimes F'$$
  Default $r=16$, spatial kernel $k=7$ (proven superior to $3\times 3$ in Woo et al. Table 2). Parameters: CAM shared MLP = **33,312** (S3) + **132,160** (S4); SAM $7\times 7$ conv (`2→1`, no bias) = **98** per stage (**196 total**) → **165,668 total**.
- **Redundancy**: In Woo et al. (2018, Table 1), CBAM's CAM was explicitly designed to **replace and outperform SE** by routing both GAP and GMP through the same shared bottleneck MLP. Putting `SE(r=16)` immediately before `CBAM(r=16)` duplicates the exact `C → C/16 → C` channel MLP (+165,472 wasted params) and applies **two consecutive sigmoid gates** ($\sigma_1 \cdot \sigma_2 \approx 0.25$ at zero-init, compounding to $\approx 0.125$ with SAM!).
- **Placement caveat (Woo et al., 2018, Fig. 3)**: In the original paper, CBAM was placed *inside* ResNet residual blocks where the identity skip `x + CBAM(F(x))` preserves signal magnitude at initialization. Placed standalone on top of ConvNeXt Stage 3/4 outputs, bare CBAM scales features by $\sigma(0) \cdot \sigma(0) = 0.25$ at step 0. **Fix**: Wrap CBAM in a residual skip (`F_out = F + gamma * CBAM(F)` with learnable scalar `gamma` initialized to `0.1` or `1.0`, or `F + CBAM(F)`) so pretrained DINOv3 representations pass unimpeded from epoch 1!

#### B. Gated Attention Pooling (Ilse, Tomczak, Welling, ICML 2018, arXiv:1802.04712)
- Formulates spatial pooling over $HW$ feature tokens $\{h_k\}_{k=1}^{HW} \subset \mathbb{R}^C$ as permutation-invariant Multiple Instance Learning (MIL):
  $$a_k = \frac{\exp\bigl(w^\top (\tanh(V h_k) \odot \sigma(U h_k))\bigr)}{\sum_{j=1}^{HW} \exp\bigl(w^\top (\tanh(V h_j) \odot \sigma(U h_j))\bigr)}, \quad z = \sum_{k=1}^{HW} a_k h_k \in \mathbb{R}^C$$
  where $V, U \in \mathbb{R}^{D \times C}$ and $w \in \mathbb{R}^{D}$. The sigmoid gate $\sigma(U h_k)$ resolves $\tanh$'s near-linear regime near zero (Ilse et al., Section 2.4).
- **Exact params per stage**: $(2CD + 3D + 1)$:
  - At $D=128$: Stage 3 (`C=512`) = **131,457**; Stage 4 (`C=1024`) = **262,529** → **393,986 total**.
  - At $D=64$: Stage 3 = **65,729**; Stage 4 = **131,265** → **196,994 total**.
- **Strengths**: Natively handles **signed** (zero-mean LayerNorm) ConvNeXt features; keeps output compact (`512 + 1024 = 1536-d`); outputs spatial heatmaps over the $14\times 14$ and $7\times 7$ face grids for webcam error diagnostics.
- **Overlap & overfitting nuance**: Because Gated Attention Pooling is **class-agnostic**, all ~16k–47k images train $(V, U, w)$ (reducing minority-class memorization risk compared to per-class MLPs). However, pairing full CBAM (which already computes a spatial map via SAM) with $D=128$ Gated Attention Pooling pushes total head size to **571k params** (`737k` with redundant SE) — **2.1×–2.8×** larger than our current 266k MLP. Shrinking to **`D=64`** (or testing Gated Attention Pooling *with* CAM-only or standalone) cuts parameters substantially while preserving spatial gating.

#### C. `GAP + GMP` Concatenation
- Zero pooling parameters; concatenates global facial context (`GAP`) with peak localized Action Unit activations (`GMP`) across Stage 3 (`512×2 = 1024-d`) and Stage 4 (`1024×2 = 2048-d`) → **`3072-d`**.
- Works cleanly on signed LayerNorm'd ConvNeXt features (though `GMP` only captures positive peaks; pairing with `GAP` retains negative-mean signal).
- **Crucial dimension warning**: Feed `3072-d` **directly** into a 7-class Cosine/Linear classifier (**21,504** classifier weights → **188,197 total head params with CBAM**, *smaller* than our current 266k MLP!). Do **not** insert a `3072 → 512 → 7` dense MLP bottleneck, which explodes to **1,579,009 params** (5.9× current head) and creates heavy overfitting risk on 285 RAF-DB Fear samples.

#### D. GeM Pooling (Radenović, Tolias, Chum, IEEE TPAMI 2019, arXiv:1711.02512) — Signed-Feature Hazard!
- Official formula (`cirtorch`):
  $$f_c = \left(\frac{1}{HW} \sum_{i=1}^{HW} \max(x_{c,i}, \epsilon)^{p}\right)^{1/p}, \quad p_0 = 3.0,\ \epsilon = 10^{-6}$$
- **Params**: Ultra-low (**2** for scalar $p$ per stage; **1,536** for per-channel $p_c$).
- **Primary-source incompatibility with ConvNeXt**: Radenović et al. (2019) applied GeM to VGG/ResNet **post-ReLU** feature maps where $x_{c,i} \ge 0$ everywhere. In `dinov3_convnext_base`, neither Stage 3 nor Stage 4 ends in ReLU (`convnext.py:71-84, 182`): Stage 4 is `LayerNorm`-centered (mean 0), so **~50% of all activations are strictly negative**. Applying standard `x.clamp(min=1e-6).pow(p)` acts as an unlearned hard ReLU that **discards ~50% of the DINOv3 representation**! Furthermore, `pow(p)` in FP16 risks overflow/gradient underflow and must run in FP32 with $p$ clamped to $[1.0, 6.0]$.
- **Workaround (only if GeM is ablated)**: Split positive/negative parts `[GeM(ReLU(x)), GeM(ReLU(-x))]` (doubles output to `3072-d` with 4 scalar $p$ params) or use signed power `sign(x) * |x|^p` before averaging — otherwise prefer `GAP + GMP` or `Gated Attention Pooling`.

### 3.3 Exact Parameter Count, Compute (MACs), Overfitting Risk & Latency Matrix

Backbone reference (`dinov3_convnext_base` @ `224×224`, $B=1$): **87,566,464 params** (`175.1 MB` in FP16), **15.354 GMACs** (**30.71 GFLOPs**; matches Liu et al., CVPR 2022 Table 1: `88.6M` incl. 1k head, `15.36G` MACs). All Option B heads below include `LayerNorm2d(512)` (1,024 params) for Stage 3 and a 7-class Scaled Cosine classifier (`D × 7 + 1` params).

| Head Variant (Stage 3 `512×14×14` + Stage 4 `1024×7×7`) | Total Head Params | vs. Current 266k MLP | Head MACs (% of Backbone) | Overfitting Risk (Fear=285 / Disgust=715) | Signed-Feature Safe? | Est. $B=1$ Eager Latency Overhead* |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| *Current Baseline: Stage-4 GAP + `LN→Linear(1024→256)→GELU→Drop→Linear(256→7)`* | 266,247 | 1.00× | 0.26M (0.0017%) | Moderate (MLP bottleneck) | Yes | ~0.5% (baseline) |
| **1. Multi-stage `GAP` + Cosine (`1536→7`)** *(control baseline)* | **11,777** | **0.04×** | 0.01M (0.0001%) | **Lowest** | Yes | **<1%** |
| **2a. Multi-stage `GeM(scalar p)` + Cosine (`1536→7`)** | 11,779 | 0.04× | ~0.2M (0.001%) | Lowest | **NO** (clips negatives!) | ~1–2% |
| **3a. Multi-stage `GAP+GMP` + Direct Cosine (`3072→7`)** | **22,529** | **0.08×** | 0.02M (0.0001%) | **Very Low** | Yes | **~1–2%** |
| *3b. Multi-stage `GAP+GMP` + Bottleneck(`3072→512`) + Cosine* | *1,579,009* | *5.93×* | *1.58M (0.010%)* | ***High (avoid)*** | *Yes* | *~2–3%* |
| **4a. Res-`CBAM(r=16,k=7)` + `GAP` + Cosine (`1536→7`)** | **177,445** | **0.67×** | 0.36M (0.0024%) | **Low** | Yes | **~3–5%** |
| **4b. Res-`CBAM(r=16,k=7)` + `GAP+GMP` + Cosine (`3072→7`)** *(Recommended Primary)* | **188,197** | **0.71×** | **0.37M (0.0024%)** | **Low** | **Yes** | **~3–5%** |
| **5c. Res-`CBAM(r=16,k=7)` + `GatedAttn(D=64)` + Cosine (`1536→7`)** *(Recommended Alt)* | **374,439** | **1.41×** | **19.80M (0.129%)** | **Low–Moderate** | **Yes** | **~4–7%** |
| **5e. `GatedAttn(D=128)` alone (no CBAM) + Cosine (`1536→7`)** | 405,763 | 1.52× | 38.73M (0.252%) | Moderate | Yes | ~3–5% |
| **5a. Res-`CBAM(r=16,k=7)` + `GatedAttn(D=128)` + Cosine (`1536→7`)** | 571,431 | 2.15× | 39.08M (0.255%) | Moderate | Yes | ~5–8% |
| *5b. `SE(r=16)` + `CBAM(r=16,k=7)` + `GatedAttn(D=128)` + Cosine* | *736,903* | *2.77×* | *39.24M (0.256%)* | *Moderate–High (redundant SE)* | *Yes* | *~6–10% (near cap)* |

*\*Latency roofline & hardware note*: NVIDIA shipped the **RTX 4070 Ti Desktop** (AD104, 240 4th-gen Tensor Cores, ~80.2 TFLOPS dense FP16, 504 GB/s GDDR6X) and **RTX 4070 Laptop** (AD106, 144 Tensor Cores, 256 GB/s GDDR6, 35–115W TGP; there is no official NVIDIA SKU named "RTX 4070 Ti Laptop", so estimates cover the full Ada Lovelace 256–504 GB/s envelope). At live-webcam batch size **$B=1$**, ConvNeXt-Base is **memory-bandwidth and kernel-launch bound**, not compute bound:
- **Backbone $B=1$ floor**: `175.1 MB` FP16 weight reads (`0.35–0.68 ms` bandwidth) + ~320–360 eager CUDA kernel launches across 36 blocks (`~2–4 ms` dispatch) → **~3.5–6.5 ms** (desktop 4070 Ti) to **~5–9 ms** (mobile Ada), giving a **10% budget of ~0.35–0.90 ms**.
- **Head $B=1$ cost**: Compute (`<0.26%` of backbone MACs) and weight traffic (`0.75–2.95 MB`, `<12 µs`) are negligible; **PyTorch eager CUDA kernel launch count** dominates! `Res-CBAM + GAP+GMP` adds ~30 small kernels (`~0.15–0.30 ms` → **~3–5%** overhead); `Res-CBAM + GatedAttn(D=64)` adds ~40 kernels (`~0.20–0.40 ms` → **~4–7%** overhead); redundant `SE + CBAM + GatedAttn(D=128)` adds ~55–60 kernels (`~0.30–0.55 ms` → **~6–10%**). With 2-pass live TTA (original + horizontal flip batched as $B=2$), kernel-launch overhead amortizes by ~2× across all candidates.

---

## 4. Cosine Classifier vs. Linear Head & Mathematical Analysis of `F.normalize -> LayerNorm`

### 4.1 Why Our Current `F.normalize(emb) -> LayerNorm(1024)` Sequence Is Redundant and Harmful

Tracing the exact forward path in `scripts/04b_finetune_backbone.py:193-195` and `src/model_loader.py:59-66, 118-122`:

```text
backbone(bx)                    ->  e = backbone.norm(GAP(Stage4))   [LayerNorm(1024, eps=1e-6); ||e||_2 ≈ sqrt(1024) = 32]
F.normalize(e, dim=1)           ->  e_hat = e / ||e||_2              [||e_hat||_2 = 1; Var(e_hat) <= 1/1024 = 9.766e-4]
head[0] = nn.LayerNorm(1024)    ->  y = g * (e_hat - mu) / sqrt(Var(e_hat) + 1e-5) + b
head[1..4]                      ->  Linear(1024->256) -> GELU -> Dropout(0.3) -> Linear(256->7)
```

This creates **triple normalization (`LayerNorm → L2-Normalize → LayerNorm`)** with three proven mathematical defects:

1. **Exact Scale Cancellation (Ba, Kiros, Hinton, 2016, arXiv:1607.06450, Section 4)**: LayerNorm is strictly invariant to positive input rescaling: $\text{LN}(\alpha e) = \text{LN}(e)$ for any scalar $\alpha > 0$ (as $\epsilon \to 0$). Setting $\alpha = 1/\|e\|_2 \approx 1/32$ in `F.normalize` divides every coordinate by $\approx 32$, and `head[0]` (`nn.LayerNorm(1024)`) immediately divides by $\sqrt{\text{Var}(\hat{e}) + 10^{-5}} \approx 1/31.84$ — **multiplying it right back by $\approx 31.84\times$**! Worse, `LayerNorm`'s learnable affine parameters $(g, b)$ and the unconstrained `Linear(1024→256)→Linear(256→7)` completely discard unit-hypersphere geometry.
2. **$1024\times$ Relative-$\epsilon$ Amplification**: Because $\|\hat{e}\|_2^2 = 1$, its per-channel second moment is strictly $\frac{1}{1024} = 9.7656 \times 10^{-4}$, forcing $\text{Var}(\hat{e}) \le 9.7656 \times 10^{-4}$ (and smaller whenever $\mu(\hat{e}) \ne 0$). PyTorch's default `nn.LayerNorm(..., eps=1e-5)` therefore becomes **>1.03% of the entire feature variance** (a $1024\times$ inflation relative to unit-variance inputs), introducing systematic shrinkage bias (verified numerically: RMS shrinks by ~0.5% even at zero mean, and far more if the mean shifts).
3. **Spurious Radial Gradient Projection During End-to-End Fine-Tuning**: During Stage-1 frozen probing (`04_train_head.py`), `F.normalize` was a static preprocessing step with no backward pass into the backbone. During Stage-2 end-to-end fine-tuning (`04b_finetune_backbone.py`), gradients flow backward through `head.LayerNorm` *and* `F.normalize` into `backbone.norm`. The Jacobian of `F.normalize` is $J_{\text{L2}}(e) = \frac{1}{\|e\|_2}(I - \hat{e}\hat{e}^\top)$, which scales incoming gradients down by $\sim 32\times$ and projects out the radial component along $e$ (while `head.LayerNorm` already projected out both $\mathbf{1}$ and $(e - \bar{e}\mathbf{1})$ and scaled gradients up by $\sim 32\times$). Removing external `F.normalize` and encapsulating normalization strictly *inside* the head eliminates this redundant distortion and cleans up the `src/model_loader.py` contract.

### 4.2 Scaled Cosine Classifier vs. Standard Linear + `Dropout(0.4)`

| Dimension | Standard Linear (`Dropout(0.4) -> Linear(D, 7)`) | Scaled Cosine Classifier (`Dropout(0.4) -> F.normalize -> s * cos(theta)`) |
| :--- | :--- | :--- |
| **Logit Equation** | $z_j = w_j^\top f + b_j$ | $z_j = s \cdot \frac{w_j^\top f}{\|w_j\|_2 \|f\|_2}$, $s = \exp(t)$ learnable scalar (`wd=0.0`) |
| **Extra Parameters** | $7D + 7$ | $7D + 1$ (6 fewer params; bias omitted unless used for Logit Adjustment) |
| **Long-Tailed Class Imbalance** (RAF-DB Fear=285 vs. Happiness~5k) | **Vulnerable**: Joint training inflates $\|w_j\|_2$ for frequent classes (Happiness/Neutral) and shrinks $\|w_j\|_2$ for tail classes (Fear/Disgust) (Kang et al., ICLR 2020, arXiv:1910.09217), requiring ad-hoc `logit_bias` patches (`configs/config.yaml:16-23`). | **Structurally balanced**: Forces $\|w_j\|_2 = 1$ for every class ($\tau = 1$ weight normalization in Kang et al., 2020), equalizing decision-boundary margins across all 7 emotions. |
| **OOD Webcam & FFHQ Resolution Shortcut** | Sensitive to feature-norm shifts $\|f\|_2$ induced by image sharpness/resolution (hi-res FFHQ Neutral vs. blurry webcam crops). | Invariant to feature magnitude $\|f\|_2$; classifies strictly by angular direction on the hypersphere $\mathbb{S}^{D-1}$ (Gidaris & Komodakis, CVPR 2018; Chen et al., ICLR 2019 *Baseline++*). |
| **Scale / Temperature Calibration ($C=7$)** | Unbounded logits self-scale automatically. | Bounded $\cos(\theta_j) \in [-1, 1]$ **requires** scale $s$ for non-vanishing softmax gradients (Wang et al., ACM MM 2017 *NormFace*; Gidaris & Komodakis, 2018). |

#### Theoretical Scale $s$ Bounds for $C = 7$ Classes (CosFace / NormFace / CLIP)
From Wang et al. (*CosFace*, CVPR 2018, arXiv:1801.09414, Section 3.2; building on *NormFace*, Wang et al., ACM MM 2017, arXiv:1704.06369), achieving expected class-center posterior probability $P_w$ across $C$ classes requires:

$$s \ge \frac{C - 1}{C} \ln\left(\frac{(C - 1) P_w}{1 - P_w}\right)$$

Evaluating explicitly for **$C = 7$ emotions**:
- $P_w = 0.90 \implies s \ge \mathbf{3.42}$
- $P_w = 0.95 \implies s \ge \mathbf{4.06}$
- $P_w = 0.99 \implies s \ge \mathbf{5.47}$
- $P_w = 0.999 \implies s \ge \mathbf{7.46}$

**Implementation takeaways:**
1. **Do NOT copy $s = 64$ from 10k-class face-recognition ArcFace/CosFace configs**: With only 7 classes and noisy FER labels + label smoothing (`0.05`), $s=64$ drives overconfident softmax saturation and unstable gradients. Initialize learnable $s = \exp(\text{logit\_scale})$ at **$s_0 \approx 12\text{–}15$** (matching CLIP's $\tau_0 = 0.07 \implies s_0 = 14.29$; Radford et al., 2021, arXiv:2103.00020; and Baseline++'s $s=10$; Chen et al., 2019), **clamp** $s \in [2.0, 50.0]$ (following CLIP's hard cap against scale explosion), and assign **`weight_decay = 0.0`** to `logit_scale`.
2. **Dropout placement**: Apply `Dropout(0.3–0.4)` **before** `F.normalize(f, dim=-1)` (dropping coordinates *after* L2 normalization breaks $\|f\|_2 = 1$ and injects random scale variance during training).
3. **Plain Scaled Cosine vs. Margin Losses (CosFace / ArcFace / Sub-center ArcFace)**:
   - **Avoid hard single-center angular margins** (CosFace $m=0.35$, ArcFace $m=0.5$) as the default for FER: FER datasets (especially merged FER2013 + AffectNet + RAF-DB) suffer substantial subjective label ambiguity (Fear↔Surprise, Anger↔Disgust, Sadness↔Neutral). Enforcing a large single-center margin on ambiguous/noisy samples creates destructive outlier gradients — the exact pathology demonstrated by Deng et al. (*Sub-center ArcFace*, ECCV 2020).
   - **Sub-center Cosine ($K=3$ sub-centers per class, no hard margin or tiny $m \le 0.1$) as a controlled optional ablation**: Uses `7 × 3 = 21` unit-norm prototypes (`32,256` params at `1536-d`), taking $\max_{k \in \{1..K\}} \cos(\theta_{j,k})$ per class (Deng et al., 2020). Emotion categories are naturally multi-modal (e.g., closed- vs. open-mouth Anger/Fear; studio vs. webcam lighting), and extra sub-centers absorb noisy AffectNet/FER2013 labels without distorting the dominant prototype. However, because RAF-DB Fear has only 285 samples (~95/sub-center at $K=3$), **default to $K=1$ Scaled Cosine** and test $K=2$ or $K=3$ only on the merged multi-dataset split as an explicit ablation.
   - **Compatibility with Logit Adjustment**: If downstream imbalance tuning adds prior-based Logit Adjustment ($\tau_{\text{la}} \log \pi_j$), it composes cleanly on top of scaled cosine logits (`s * cos(theta_j) + tau_la * log(pi_j)`).

---

## 5. Concrete Architecture & Ablation Proposal for Ticket #15

To keep ablations clean and reversible against our `0.8476` RAF-DB `test_clean` / `0.5000` webcam baseline:

1. **Recommended Default Candidate (Option B-Lite — `CBAM + GAP+GMP + Cosine`)**:
   - Extract `(f3, f4) = backbone.get_intermediate_layers(x, n=[2, 3], reshape=True, norm=True)` (`f3: [B, 512, 14, 14]`, `f4: [B, 1024, 7, 7]`).
   - Normalize `f3` via FP32-safe per-pixel `LayerNorm2d(512, eps=1e-6)` inside the head.
   - Apply **Residual `CBAM(r=16, k=7)`** (`f + gamma * cbam(f)`, learnable scalar `gamma`, `wd=0.0`) independently to `f3` and `f4`.
   - Pool each stage via **`[GAP, GMP]`** → concatenate to **`3072-d`**.
   - Classify via **`Dropout(0.4) → F.normalize(dim=-1) → ScaledCosineLinear(3072, 7)`** ($s_0 = 14.29$, clamped $[2, 50]$, `wd=0.0`).
   - **Footprint**: **188,197 params** (smaller than current 266k MLP!), **0.0024% backbone MACs**, **~3–5% $B=1$ eager latency**.
2. **Recommended Spatial-MIL Ablation (Option B-MIL — `CBAM + GatedAttn(D=64) + Cosine`)**:
   - Swap `[GAP, GMP]` for per-stage **Gated Attention Pooling (`D=64`)** → **`1536-d`** → `Dropout(0.4) → ScaledCosineLinear(1536, 7)`.
   - **Footprint**: **374,439 params**, **0.13% backbone MACs**, **~4–7% $B=1$ eager latency**, plus interpretable `14×14` / `7×7` spatial attention maps for webcam failure diagnostics.
3. **Checkpoint Contract Note (`src/model_loader.py`)**:
   - Keep `l2_normalize` external fallback **only** when loading legacy `arch in {"linear", "mlp"}` checkpoints.
   - For new multi-stage checkpoints (`arch in {"multistage_cbam_gapgmp_cosine", "multistage_cbam_gated_cosine", ...}`), store `feature_stages: [2, 3]`, `use_intermediate_layers: true`, `l2_normalize: false` (since normalization lives inside the head!), and `head_kwargs` in the checkpoint dict so `load_fer_models()` and `forward_logits_batch()` transparently dispatch legacy vs. multi-stage checkpoints across `app/live_fer.py`, `scripts/05_predict_image.py`, and `scripts/eval_webcam.py`.

---

## Primary Sources Cited

1. **Local DINOv3 Source Code (Meta AI)**:
   - `dinov3 source code/dinov3/models/convnext.py` (lines 42–350: `Block`, `LayerNorm`, `ConvNeXt.__init__`, `self.norms`, `forward_features_list`, `_get_intermediate_layers`, `get_intermediate_layers`, `convnext_sizes`)
   - `dinov3 source code/dinov3/hub/backbones.py` (lines 160–196, 555–582: `dinov3_convnext_base`, hardcoded `drop_path_rate=0`, `patch_size=None`)
   - `dinov3 source code/dinov3/train/param_groups.py` (lines 56–108: zero weight decay on bias/norm/`gamma`)
   - `dinov3 source code/dinov3/configs/train/distillation_convnext/convnext_base_p16.yaml` (lines 13–28: `clip_grad: 3.0`, warmup/cosine schedule)
   - `dinov3 source code/dinov3/eval/detection/models/backbone.py` (lines 69–80: per-stage `LayerNorm2D` after `get_intermediate_layers`)
   - `dinov3 source code/dinov3/eval/depth/models/encoder.py` (lines 105–117: `get_intermediate_layers` API usage)
2. **Local FER Codebase**:
   - `src/model_loader.py` (lines 22–148: `load_backbone`, `build_head`, `forward_logits_batch`)
   - `scripts/04b_finetune_backbone.py` (lines 142–201: current unfreezing, param groups, AdamW, `F.normalize` training path)
   - `configs/config.yaml` (lines 16–23: post-hoc `logit_bias`)
3. **DINOv3**: Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., et al. (2025). *DINOv3*. Meta AI / Inria. `arXiv:2508.10104`.
4. **ConvNeXt**: Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *A ConvNet for the 2020s*. CVPR 2022. `arXiv:2201.03545`; official repository [`facebookresearch/ConvNeXt`](https://github.com/facebookresearch/ConvNeXt) (`models/convnext.py`, `optim_factory.py` [`get_num_layer_for_convnext`, `len(param.shape) == 1` no-decay], `TRAINING.md`).
5. **SE-Net**: Hu, J., Shen, L., & Sun, G. (2018). *Squeeze-and-Excitation Networks*. CVPR 2018. `arXiv:1709.01507`.
6. **CBAM**: Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module*. ECCV 2018. `arXiv:1807.06521` (Section 3, Fig. 3, Tables 1–2).
7. **Attention-based Deep MIL (Gated Attention Pooling)**: Ilse, M., Tomczak, J. M., & Welling, M. (2018). *Attention-based Deep Multiple Instance Learning*. ICML 2018. `arXiv:1802.04712` (Section 2.4).
8. **GeM Pooling**: Radenović, F., Tolias, G., & Chum, O. (2019). *Fine-tuning CNN Image Retrieval with No Human Annotation*. IEEE TPAMI 41(7), 1655–1668. `arXiv:1711.02512`; official `cirtorch` implementation.
9. **Layer Normalization**: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization*. `arXiv:1607.06450` (Section 4: scale-invariance properties).
10. **Cosine Classifiers, Metric Learning & Long-Tailed Recognition**:
    - Wang, F., Xiang, X., Cheng, J., & Yuille, A. L. (2017). *NormFace: L2 Hypersphere Embedding for Face Verification*. ACM MM 2017. `arXiv:1704.06369`.
    - Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). *CosFace: Large Margin Cosine Loss for Deep Face Recognition*. CVPR 2018. `arXiv:1801.09414` (Section 3.2: scale $s$ lower bound).
    - Gidaris, S., & Komodakis, N. (2018). *Dynamic Few-Shot Visual Learning without Forgetting*. CVPR 2018. `arXiv:1804.09458`.
    - Chen, W.-Y., Liu, Y.-C., Kira, Z., Wang, Y.-C. F., & Huang, J.-B. (2019). *A Closer Look at Few-shot Classification* (*Baseline++*). ICLR 2019. `arXiv:1904.04232`.
    - Kang, B., Xie, S., Rohrbach, M., Yan, Z., Gordo, A., Feng, J., & Kalantidis, Y. (2020). *Decoupling Representation and Classifier for Long-Tailed Recognition*. ICLR 2020. `arXiv:1910.09217`.
    - Deng, J., Guo, J., Liu, T., Gong, M., & Zafeiriou, S. (2020). *Sub-center ArcFace: Boosting Face Recognition by Large-Scale Noisy Web Faces*. ECCV 2020.
    - Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (*CLIP*). ICML 2021. `arXiv:2103.00020` (learnable `logit_scale` init `ln(1/0.07)` & clamping).
11. **LP-FT (OOD Robustness)**: Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution*. ICLR 2022. `arXiv:2202.10054`.
12. **EARS-Net (Metadata/Abstract Verification Only)**: Bagga, S., & Makwana, H. (2026). *Facial Expression Recognition System Using a Hybrid CNN and LSTM Model*, IJETT 74(1), 317–332, DOI `10.14445/22315381/IJETT-V74I1P125`; and *Improving Facial Expression Recognition with Generative Adversarial Networks and Hybrid Deep Learning Architectures*, *Results in Engineering* (2026).
13. **Hardware Specs**: NVIDIA Ada Lovelace GPU Architecture specifications — GeForce RTX 4070 Ti Desktop (AD104, 504 GB/s GDDR6X, ~80.2 TFLOPS dense FP16) and GeForce RTX 4070 Laptop GPU (AD106, 256 GB/s GDDR6, 144 Tensor Cores).
