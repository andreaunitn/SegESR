# SegESR: Segmentation Enhanced Super-Resolution

> **SegESR** conditions a diffusion super-resolution model on SAM 2: the features of its image encoder and its masks,
> computed on the low-resolution input, guide the generation to keep the structure of the scene. On this branch
> (`freqortho-sam`) SegESR is built on [FreqOrtho-SR](https://github.com/sonhm3029/FreqOrtho-SR) (ECCV 2026), a
> one-step model on Stable Diffusion 2.1. The SeeSR-based version (ECCV 2026 submission, spatial SMCA, hybrid PAFB) is
> archived in `archive/segesr_seesr/` (see `docs/ARCHIVE.md`).

`train.py` (training) and `test.py` (inference) in the repository root are the two entry points.

---

## 🚧 Current status

The hybrid PAFB on SeeSR stays about 1.5 dB PSNR below the 2026 one-step models, so the SAM 2 conditioning moves to
FreqOrtho-SR, the strongest of them in fidelity in our protocol (RealSR 26.39 dB, DRealSR 29.25 dB).

**TODO**
- [ ] Setup: SAM 2 in the one-step environment, FreqOrtho-SR weights (`cluster/setup_onestep.sh`)
- [ ] Smoke test of training (memory, speed, losses) and of the evaluation
- [ ] Train the full model and the three ablations (SICA only, no SAM 2 loss, SAM 2 loss only)
- [ ] Evaluate on RealSR, DRealSR, DIV2K-Val, RealLR200 against FreqOrtho-SR
- [ ] Reliability-weighted masks (stability score / predicted IoU)
- [ ] Hallucination metric and missing baselines asked by the reviewers (CODSR, RASS, DTPSR)

---

## 🧩 Method

FreqOrtho-SR restores an image in one UNet pass, with a pixel LoRA (a mixture of experts routed by FFT features) and a
semantic LoRA; at inference its prompt is empty, so the model sees no semantics of the scene. SegESR adds them from
SAM 2, computed on the bicubic-upsampled LR:

* **SICA** (SAM Image Cross-Attention): cross-attention from the UNet features to the last stage of the SAM 2 Hiera
  encoder (1152 channels, 32×32 tokens).
* **Spatial SMCA** (SAM Masks modulation): the logits of the N ≤ 150 largest SAM 2 masks, aggregated by a pixel-wise
  maximum, modulate the features as h·(1+γ)+β (as SPADE).
* **SAM 2 perceptual loss**: the MSE between the SAM 2 encoder features of the output and of the ground truth.

The branches sit after each of the 16 transformers of the UNet: h → h + ZeroConv(SICA(h)) → SMCA(h). The ZeroConv and
the γ/β convs start at zero, so the model starts exactly as FreqOrtho-SR, which stays frozen; only the branches (~70M
parameters) are trained. They are attached with forward hooks (`segesr/onestep/sam_branches.py`), so the UNet, its LoRA
adapters and its checkpoints are untouched.

Losses: those of the semantic phase of FreqOrtho-SR, L2 + 2 LPIPS + CSD, plus 0.1 × the SAM 2 loss. Batch 8
(1 × 8 accumulation), lr 5e-5 (1e-5 for the convs that start at zero, which sum hundreds of channels), fp16 (the cluster
GPUs lack bf16), gradient checkpointing (peak 21 GB without it).

## 🛠️ Environment

Two virtual environments on the same container (`pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel`):

* `~/venvs/onestep` (`requirements-onestep.txt`, diffusers 0.25, peft, SAM 2): FreqOrtho-SR, `train.py`, `test.py`
  and the metrics of the one-step baselines. `sbatch cluster/setup_onestep.sh` builds it, fetches the code of
  FreqOrtho-SR into `preset/external/` and its weights and SD 2.1-base into `preset/models/`, and runs the tests.
* `~/venvs/segesr` (`requirements-cluster.txt`): the metrics and the data preparation. `sbatch cluster/setup_env.sh`.

SAM 2.1 weights come from the Hugging Face Hub (`facebook/sam2.1-hiera-large`) on first use.

## 📦 Data

Training: 15% of [LSDIR](https://huggingface.co/ofsoundof/LSDIR) plus the first 5K images of FFHQ, as 512×512 GT crops
with Real-ESRGAN degradations (`sbatch cluster/download_datasets.sh`, then
`sbatch cluster/prepare_data.sh preset/datasets/train_datasets/LSDIR/finetune_subset preset/datasets/train_datasets/LSDIR`):

```
preset/datasets/train_datasets/LSDIR/
    gt/<stem>.png           GT, 512×512
    lr/<stem>.png           LR, 128×128
    sr_bicubic/<stem>.png   bicubic-upsampled LR, 512×512 (the model input)
    tag/<stem>.txt          RAM tags of the GT (the training prompt, as in FreqOrtho-SR)
    sam_embeds/<stem>.pt    last Hiera stage of SAM 2 on sr_bicubic, (1, 1152, 32, 32)
    seg_embeds/<stem>.pt    SAM 2 mask decoder logits on sr_bicubic, (N, 1, 256, 256)
```

The last 64 stems are held out for validation. Test sets: RealSR, DRealSR, DIV2K-Val and RealLR200 in
`preset/datasets/test_datasets/<name>/{test_LR,test_HR}`.

## 🌈 Train

```bash
RUN=full sbatch cluster/onestep_train.sh                                           # SICA + spatial SMCA + SAM 2 loss
RUN=image_only TRAIN_ARGS="--no_mask" sbatch cluster/onestep_train.sh              # SICA only: no masks at inference
RUN=no_samloss TRAIN_ARGS="--lambda_sam 0" sbatch cluster/onestep_train.sh         # without the SAM 2 loss
RUN=samloss_lora TRAIN_ARGS="--mode lora" sbatch cluster/onestep_train.sh          # SAM 2 loss only (semantic LoRA): no SAM 2 at inference
RUN=zero_lr5e5 TRAIN_ARGS="--zero_init_lr 5e-5 --warmup_steps 250" sbatch cluster/onestep_train.sh   # faster zero convs
RUN=mask_coarse TRAIN_ARGS="--mask_min_channels 1280" sbatch cluster/onestep_train.sh     # SMCA on the 6 coarse blocks only
RUN=mask_nobeta TRAIN_ARGS="--no_mask_beta" sbatch cluster/onestep_train.sh              # SMCA without beta: h * (1 + gamma)
RUN=lr_guide TRAIN_ARGS="--mode guide --lambda_sam 0 --no-gradient_checkpointing" sbatch cluster/onestep_train.sh   # LR guidance branch (GuideSR-like), no SAM
RUN=smoke TRAIN_ARGS="--max_steps 20 --val_count 8 --val_every 10 --save_every 10 --log_every 2" sbatch cluster/onestep_train.sh
```

Outputs in `preset/train_output/freqortho_sam/<run>/`: `checkpoints/sam_branches_<step>.pt` (or `model_<step>.pkl` with
`--mode lora`, in the FreqOrtho-SR format), `log.jsonl` (losses, gradient norm, how far the zero convs moved, speed,
peak memory), `val.jsonl` (PSNR and LPIPS on the held-out images, and `branch_change`: how much the branches change the UNet
features, ‖Δh‖/‖h‖ averaged over images and blocks), `config.json`. A run past the 1-day limit saves its
state and resubmits itself; it refuses to resume with another code revision. All flags: `python train.py --help`.

Checkpoints are chosen on `val.jsonl`, never on the test sets.

## 🚀 Test

```bash
MODELS="freqortho_sam_full=preset/train_output/freqortho_sam/full/checkpoints/sam_branches_4000.pt" \
    DATASETS="RealSR DRealSR" sbatch cluster/onestep_baselines.sh
```

`test.py` keeps everything of the FreqOrtho-SR test script (preprocessing, one-pass mode, empty prompt, latent and VAE
tiling, AdaIN color fix), so the outputs compare with the `freqortho` baseline; each latent tile reads its part of the
SAM 2 inputs, which are computed once per test set and cached in `preset/datasets/sam_cache/<dataset>/`.
`cluster/onestep_baselines.sh` writes the outputs to `preset/datasets/output/<name>/<dataset>/sample00/` (through a
temporary `raw/` next to it) and the metrics to `metrics/<dataset>/results_<name>.json`. The same script runs the
`freqortho` baseline (`MODELS=freqortho`); the code and weights of the other one-step baselines (PiSA-SR, OSEDiff,
FiDeSR) are archived in `preset/archive/` (see `docs/ARCHIVE.md`), their metrics stay in `metrics/`.

Results: `python3 data_tools/results_table.py freqortho freqortho_sam_full` (one table per dataset).

## 🖥️ Cluster workflow

The cluster only runs committed code. `cluster/hpc sync` pushes the current branch and pulls it in `~/SegESR` on the
cluster; `cluster/hpc submit [VAR=val...] [sbatch options] <script>` syncs, submits and stores the commit in the job
comment. Logs go to `slurm_logs/<job name>_<jobid>.log`. Commands step by step: `commands.txt`.

**Dashboard.** `python3 tools/dashboard/server.py` (on your computer, standard library only) serves a page at
http://localhost:8000 with the jobs, the training and test runs, the metrics, the errors, the disk usage and the job
history, collected over SSH every minute.

## Tools

| Path | Content |
|---|---|
| `train.py`, `test.py` | Training and inference of SegESR on FreqOrtho-SR |
| `segesr/onestep/sam_branches.py` | SICA and spatial SMCA after each transformer of a diffusers UNet, attached with hooks |
| `segesr/onestep/sam2_inputs.py` | SAM 2 generator, perceptual-loss encoder and conditions, with the settings of the training data |
| `segesr/models/sam_layers.py`, `segesr/utils/sam_utils.py` | Spatial modulation and zero conv; SAM 2 loading, conditions, mask aggregation |
| `cluster/onestep_train.sh` | Training job (resubmits itself past the time limit) |
| `cluster/onestep_baselines.sh` | Generation and metrics of FreqOrtho-SR and SegESR on it (and of the archived one-step baselines) |
| `data_tools/metrics.py`, `data_tools/fine_structure.py` | Full- and no-reference metrics; per-band and edge metrics |
| `data_tools/results_table.py` | One table per dataset from the metric files (standard library only) |
| `data_tools/collect_sr.py` | Brings the outputs of the one-step test scripts to the layout the metrics read |
| `data_tools/make_paired_data.py`, `make_tags.py`, `sam_processing.py` | Training data: degraded pairs, RAM tags, SAM 2 inputs (`scripts/prepare_data.sh`) |
| `data_tools/download_data.py` | Test and training datasets, base models |
| `data_tools/fidesr_test.py`, `cluster/setup_fidesr.sh` | FiDeSR baseline |
| `cluster/setup_env.sh`, `cluster/setup_onestep.sh`, `cluster/env.sh`, `cluster/hpc` | Environments, shared job helpers, local helper |
| `third_party/` | Vendored `basicsr` (degradations) and `ram` (tags) |

Tests: `python -m pytest` (only `tests/`; the archived tests are not collected).

## 📜 Credits & Acknowledgments

Built on [FreqOrtho-SR](https://github.com/sonhm3029/FreqOrtho-SR) (ECCV 2026), [PiSA-SR](https://github.com/csslc/PiSA-SR)
(CVPR 2025), [SAM 2](https://github.com/facebookresearch/sam2) and, for the first version, [SeeSR](https://github.com/cswry/SeeSR)
(CVPR 2024).

```
@article{ravi2024sam,
  title={Sam 2: Segment anything in images and videos},
  author={Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and R{\"a}dle, Roman and Rolland, Chloe and Gustafson, Laura and others},
  journal={arXiv preprint arXiv:2408.00714},
  year={2024}
}
@inproceedings{wu2024seesr,
  title={Seesr: Towards semantics-aware real-world image super-resolution},
  author={Wu, Rongyuan and Yang, Tao and Sun, Lingchen and Zhang, Zhengqiang and Li, Shuai and Zhang, Lei},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={25456--25467},
  year={2024}
}
```

## 👨‍💻 Maintainers
* **Andrea Tomasoni**

## 🎫 License
This project and related weights are released under the [Apache 2.0 license](LICENSE).
