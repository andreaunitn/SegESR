# Binary FreqOrtho-SR: where things are

Direction of the roadmap node `binary` (tools/dashboard/roadmap.json): FreqOrtho-SR (one-step SD 2.1) with 1-bit weights
in the UNet, then fewer bits everywhere. Scripts run from the repository root; on the cluster through the sbatch files
in `cluster/`.

## Pipeline

| step | code | cluster | output |
|---|---|---|---|
| 0. choose the layers kept at more bits automatically, under a memory budget (probe, plan, cheap test) | `binary/auto_precision.py` | `cluster/binary/auto_precision.sh` | `preset/train_output/binary_auto/plan_<base>_auto_<p>.json` |
| 1. train the 1-bit UNet (fp16 groups with `--keep_fp`, e.g. mix_hr, or the layers of a plan with `--keep_layers`) | `train.py` | `cluster/onestep_train.sh` | `preset/train_output/binary/<run>/` |
| 2. low-bit checkpoint of a run, no training (8/4-bit kept blocks, quantized inputs, rotation, VAE) | `binary/make_lowbit.py` | `cluster/binary/make_lowbit.sh` | `preset/train_output/binary_lowbit/<run>[_rot]/binary_<config>.pt` |
| 3. train the low-bit checkpoint | `train.py --lowbit <checkpoint>` | `cluster/binary/make_lowbit.sh` (`TRAIN=`) or `cluster/onestep_train.sh` | `preset/train_output/binary/<run>_<config>/` |
| 4. benchmarks (RealSR, DRealSR, DIV2K, RealLR200) | `test.py --checkpoint ...` | `cluster/onestep_baselines.sh` (`MODELS=`) | `metrics/<dataset>/results_<model>.json`, table: `data_tools/results_table.py` |
| size and operations | `data_tools/efficiency.py` | called by `make_lowbit.sh` | `metrics/Efficienza/results_<model>.json` |
| real speed on CPU: fp32 pipeline, layers in fp32 / INT8 / our W1A8 kernels (`binary/cpu_kernels.cpp`) | `binary/cpu_speed.py` | `cluster/binary/cpu_speed.sh` | `preset/train_output/binary_speed/report.txt` |

## Modules

- `segesr/binary.py`: binarization (alpha * sign per output channel), training form, packed checkpoints, FreqOrtho-SR builder.
- `segesr/lowbit.py`: 8/4-bit weights, quantized inputs, rotation of the inputs, checkpoint format, training form (LSQ).
- `segesr/quant_calib.py`: calibration shared by the tests and `make_lowbit.py` (Bench, ranges, per-channel scaling, rotation plan).

## Quick tests without training (`binary/quick_tests/`, cluster: `cluster/binary/quick_tests.sh`)

| test | roadmap node | results |
|---|---|---|
| `sensitivity.py`: which groups of layers stand 1 bit (`cluster/binary/sensitivity.sh`) | binary-sens | `preset/train_output/binary_sens/` |
| `act_quant.py` (`TEST=act`): inputs at 8 and 4 bits | binary-act | `preset/train_output/binary_act/<run>/` |
| `hr_quant.py` (`TEST=hr`): fp16 blocks at 8 and 4 bits, per-channel scaling | binary-lowbit | `preset/train_output/binary_hr/<run>/` |
| `ideas.py` (`TEST=ideas`): sparse/low-rank branches, rotation for 4-bit inputs, VAE at 8 bits | binary-sparse, binary-rot-a4, binary-vae8 | `preset/train_output/binary_ideas/<run>[_vae]/` |

Each test fixes its pass/fail rules in its docstring before the results; outcomes are in the roadmap.

## Baselines

PassionSR (`reproduce/passionsr/`), the other compared methods (`reproduce/`) and OSEDiff run through `cluster/onestep_baselines.sh`.
