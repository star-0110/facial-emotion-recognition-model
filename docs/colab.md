# Remote Compute via Colab CLI

Use Google Colab through the `colab` CLI (`google-colab-cli`) for workloads that require GPU acceleration, high RAM, or heavy compute beyond the local machine.

For the full CLI reference and latest flags, query the environment directly: `colab help <cmd>` or `colab skill`.

## When to offload vs. run locally

| Workload | Where to run | Scripts / examples |
| :--- | :--- | :--- |
| **GPU-bound DL extraction & training** | **Colab GPU** (`--gpu T4`, `L4`, or `A100`) | `scripts/03_extract_embeddings.py`, `scripts/06_embed_fer2013.py`, `scripts/06b_embed_affectnet.py`, `scripts/04_train_head.py`, `scripts/04b_finetune_backbone.py` |
| **Heavy classical ML sweeps / ensembles** | **Colab CPU (`--high-mem`) or GPU** | `scripts/ml_benchmark.py`, `scripts/ml_imbalance_study.py`, `scripts/ml_train.py` (multi-family CV, SMOTE/imbalance grids, boosting/stacking) |
| **Unit tests, reports, single-image inference** | **Local** | `pytest`, `unittest`, `scripts/ml_report.py`, `scripts/05_predict_image.py`, `scripts/ml_predict_image.py` |
| **Webcam capture & live demo** | **Local only** (needs local camera) | `app/live_fer.py`, `scripts/capture_webcam_eval.py`, `scripts/eval_webcam.py`, `scripts/ml_eval_webcam.py` |

## Prerequisites & authentication

1. **Install** (if `colab` is not on `PATH`):
   ```bash
   uv tool install google-colab-cli
   # or: pip install google-colab-cli
   ```
2. **Verify auth** before provisioning:
   ```bash
   colab sessions   # read-only check; lists active runtimes
   colab whoami     # prints active account, scopes, and expiry
   ```
3. **Auth modes** (global flag placed *before* the subcommand):
   - `--auth=oauth2` (default): opens a browser login on first run and caches the token in the OS keyring.
   - `--auth=adc` (headless / agent use): re-mint Application Default Credentials with all four required scopes:
     ```bash
     gcloud auth application-default login \
       --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
     ```
     Then pass `colab --auth=adc <subcommand> ...`.
   - `colab auth` injects VM-side GCP credentials for BigQuery/GCS inside the kernel; it is separate from CLI authentication and requires a human TTY.

## Standard workflow

Every remote session runs under `/content` on a billable VM. Complete all steps through teardown.

### 1. Provision a named session

Always pass `-s <name>` so later commands target the exact runtime. Isolate parallel or agent runs with `--config /tmp/<job>.json`.

```bash
# GPU runtime (DL extraction / head training / ConvNeXt fine-tuning)
colab new -s fer-gpu --gpu T4

# Higher-tier GPU or high-RAM shape (requires Colab Pro / Pro+)
colab new -s fer-a100 --gpu A100 --high-mem

# CPU high-RAM runtime (heavy scikit-learn / LightGBM / XGBoost sweeps)
colab new -s fer-ml --high-mem
```

- Supported `--gpu`: `T4`, `L4`, `G4`, `H100`, `A100`. Supported `--tpu`: `v5e1`, `v6e1`.
- An unrecognized `--gpu` silently falls back to `A100`. An HTTP `400` on `colab new` means the account lacks entitlement for that shape—fall back to `--gpu T4` or omit `--gpu` for CPU.
- **Done when:** `colab status -s <name>` reports the expected hardware and `IDLE`.

### 2. Sync code and required assets

The VM starts clean at `/content`. Clone the repo or upload local code plus whichever gitignored assets the script needs:
- **Backbone weights:** `dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth` (needed for embedding extraction and `04b_finetune_backbone.py`).
- **Datasets:** `data/` subsets required by extraction or fine-tuning.
- **Cached embeddings:** `outputs/embeddings/<mode>/` (sufficient for `04_train_head.py` and all `scripts/ml_*.py` jobs—much smaller than raw image datasets).

Use explicit `/content/...` remote paths:
```bash
colab upload -s fer-gpu local/path/archive.tar.gz /content/archive.tar.gz
colab ssh -s fer-gpu -- 'mkdir -p /content/repo && tar -xzf /content/archive.tar.gz -C /content/repo' </dev/null
```
(For large assets already in Google Drive, a human can mount Drive interactively via `colab drivemount -s <name>`.)

- **Done when:** required scripts, `configs/config.yaml`, and input assets exist under `/content/repo`.

### 3. Install dependencies

Colab VMs ship with CUDA-enabled PyTorch. Install the project's additional dependencies as needed:
```bash
colab install -s fer-gpu -r requirements.txt
# For classical ML track (LightGBM, XGBoost, imbalanced-learn, etc.):
colab install -s fer-ml -r requirements-ml.txt
```
- **Done when:** imports succeed on the VM (e.g. `colab ssh -s fer-gpu -- 'python -c "import torch; print(torch.cuda.is_available())"' </dev/null`).

### 4. Execute the workload

Choose the execution mode that matches the task:

- **Repo CLI scripts (preferred):** run via `colab ssh -s <name> -- <cmd>` with `</dev/null` in non-interactive shells so exit codes propagate cleanly:
  ```bash
  colab ssh -s fer-gpu -- 'cd /content/repo && python scripts/04b_finetune_backbone.py --include-fer2013 --include-affectnet --epochs 4 --batch-size 16 --patience 2' </dev/null
  ```
  If SSH is unavailable (no local SSH key or HTTP `429` concurrent-session limit), run via `colab exec` with `--timeout 0` and `subprocess.run(..., check=True)` so non-zero exits are not swallowed.
- **Local Python file against an existing session:**
  ```bash
  colab exec -s fer-gpu -f path/to/job.py --timeout 0
  ```
  Pass `--timeout 0` for any long training or CV job—the default `--timeout` is `30.0` seconds without output. Kernel state persists across `colab exec` calls in the same session.
- **Self-contained one-shot job (auto-provisions and auto-stops):**
  ```bash
  colab run --gpu T4 --timeout 0 path/to/standalone_job.py [args...]
  ```
  `colab run` stops the VM automatically even on error (unless `--keep` is passed).

**Non-interactive rule for agents:** run `colab ssh` only with `-- <cmd>`, and keep `colab repl`, `colab auth`, and `colab drivemount` for humans at a TTY.

- **Done when:** command exits `0` and expected outputs (`outputs/head/best.pt`, `outputs/finetuned/best.pt`, `outputs/embeddings/...`, `outputs/ml/...`) exist on the VM.

### 5. Download outputs locally

Pull produced checkpoints, embeddings, metrics, or `.joblib` artifacts back before stopping the VM (everything on `/content` is ephemeral):
```bash
colab download -s fer-gpu /content/repo/outputs/finetuned/best.pt outputs/finetuned/best.pt
```
For directories (e.g. `outputs/embeddings/` or `outputs/ml/`), tar on the VM, download the archive, and extract locally.

- **Done when:** downloaded files exist locally and pass integrity/load checks.

### 6. Stop the session (mandatory)

Always release the VM immediately after retrieving artifacts—idle VMs consume compute units.

```bash
colab stop -s fer-gpu
colab sessions   # confirm the session is gone
```

- **Done when:** `colab sessions` no longer lists the session.

## Troubleshooting & recovery

- **`401` / `403`:** missing CLI credentials or ADC scopes. Run `colab whoami` and re-authenticate with `--auth=oauth2` or the 4-scope `gcloud` command above.
- **`404` / session not found:** backend pruned the VM. Run `colab sessions` to prune stale state, then provision fresh with `colab new`.
- **Wedged kernel or timeout:** reset with `colab restart-kernel -s <name>` (keeps VM and `/content` files), or `colab stop` and re-create.
- **Inspect failures:** `colab log -s <name> -n 30` shows recent execution events; `colab log -s <name> -o run.ipynb` exports the session history.
