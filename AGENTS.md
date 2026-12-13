## Agent skills

### Issue tracker

Issues and specs live as GitHub Issues in `star-0110/facial-emotion-recognition-model` (using the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical 5-label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.

## Agent roles and delegation

Neon (Antigravity) is the engineering lead and final reviewer; GitHub Copilot and OpenCode are implementation workers. Read `docs/agents/delegation.md` before delegating tasks or reviewing delegated work.

## Remote compute (Colab CLI)

Offload GPU, high-RAM, and heavy compute workloads (embedding extraction, DINOv3 fine-tuning, head training, large classical ML sweeps/ensembles) to Google Colab via the `colab` CLI. Read `docs/colab.md` before provisioning a session or running hardware-intensive scripts.
