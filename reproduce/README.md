# Reproduction of the methods we compare with

Each method we compare with has its own folder here, with the official code run as its README says. The outputs
are scored with our protocol: same LR images, same metrics code (`data_tools/metrics.py`), RealSR, DRealSR and
DIV2K. The scores appear in the Valutazioni section of the dashboard, in the "Metodi di confronto" group.

## Folder layout

| Path | What it is |
|---|---|
| `<method>/setup.sh` | One-time setup, downloads only; run it on the login node. It fetches the official code at a pinned commit into `preset/external/<Repo>` and the weights into `preset/models/<method>`. When the method needs package versions of its own, it also creates the virtual environment `~/venvs/repro_<name>` on the container torch. |
| `<method>/infer.sh` | Defines `repro_generate <model> <LR dir> <output dir>`, the official inference command. `cluster/onestep_baselines.sh` sources it for any model whose name, up to the first `_`, is a folder here. |
| `<method>/*.py` | A thin wrapper, only where the official script cannot run as it is. The docstring says what changes; the model never does. |
| `common.sh` | Shared helpers: code at a commit, virtual environments, Hugging Face and Google Drive downloads, resuming. |
| `launch.py` | Shared helper: runs an official script with stand-ins for modules that are missing or moved. |
| `gdrive_pick.py` | Shared helper: downloads only part of a Google Drive folder. |
| `sd_turbo.sh` | Shared helper: SD-Turbo, used by S3Diff and InvSR. |
| `submit_all.sh` | Submits the evaluation jobs: one per method, or one per dataset for the slow ones. |

## Usage

From the repository root:

```bash
bash reproduce/<method>/setup.sh       # login node, once per method
bash reproduce/submit_all.sh            # or: bash reproduce/submit_all.sh adcsr sinsr
python3 data_tools/results_table.py freqortho adcsr sinsr ...
```

## Methods

### Main table

| Model name | Method | Type | Base | Setting |
|---|---|---|---|---|
| `osediff` | OSEDiff (NeurIPS 2024) | one-step, FP | SD 2.1 | already in `cluster/onestep_baselines.sh` |
| `sinsr` | SinSR (CVPR 2024) | one-step, FP | ResShift | `--one_step` |
| `passionsr_u_w8a8`, `_uv_w8a8`, `_u_w6a6`, `_uv_w6a6`, `_fp` | PassionSR (CVPR 2025) | quantization | OSEDiff | official configs |
| `bimacosr` | BiMaCoSR (ICML 2025) | 1-bit weights | SinSR | released checkpoint |
| `adcsr` | AdcSR (CVPR 2025) | pruning + distillation | OSEDiff | epoch 200 |
| `tinysr` | TinySR (CVPR 2026 Findings) | pruning | TSD-SR (SD3) | README command |

### Context rows

| Model name | Method | Type | Base | Setting |
|---|---|---|---|---|
| `resshift` | ResShift (NeurIPS 2023) | 4 steps | own | v3 |
| `stablesr` | StableSR (IJCV 2024) | 200 steps | SD 2.1 | 512 model, tiled, `dec_w` 0.5, AdaIN |
| `diffbir` | DiffBIR (ECCV 2024) | 50 steps | SD 2.1 | v2, no captioner, cfg 4, tiled VAE |
| `pasd` | PASD (ECCV 2024) | 20 steps | SD 1.5 | defaults, `--upscale 4` |
| `s3diff` | S3Diff (ECCV 2024) | one-step | SD-Turbo | wavelet color fix |
| `tsdsr` | TSD-SR (CVPR 2025) | one-step | SD3 | `tsdsr-mse` checkpoint, AdaIN (README evaluation setting) |
| `invsr` | InvSR (CVPR 2025) | one-step | SD-Turbo | 1 step, wavelet color fix |

`seesr` and `pisasr` were scored earlier, outside this folder.

### Not reproducible, cited with their published numbers

These have no public code or weights (checked on 31 Dec 2026):
- QArtSR
- the generic PTQ baselines in the PassionSR and QArtSR papers (MinMax, Q-Diffusion, PTQ4DM, EfficientDM, ...)
- TOC-SR
- SPGSR
- PocketSR
- Edge-SD-SR

BiMaCoSR's code includes its binarization baselines on SinSR (XNOR, ReActNet, BBCU, ReSTE, HORQ, BiDM), but only the BiMaCoSR checkpoint is released. The others would have to be trained.
