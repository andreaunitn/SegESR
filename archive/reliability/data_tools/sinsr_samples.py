"""
M samples of SinSR (one step, the model of Adame et al. 2025) per LR image, each from its own seed: the baseline of the
conformal masks (conformal_reliability.py --sinsr). Runs in the one-step environment with the SinSR code in
preset/external/SinSR, its weights in preset/models/sinsr (linked as preset/external/SinSR/weights) and its extra
packages (loguru, scikit-image) in preset/external/sinsr_deps.

Sample m of every image is written to <out_dir>/s<m>/<stem>.png (512x512 for a 128x128 LR); samples already complete
are skipped. As in Adame et al., the noise of the single step is the only randomness: seed + m for sample m.

Usage (from the repository root):
    python data_tools/sinsr_samples.py -i preset/datasets/test_datasets/RealSR/test_LR \
        -o preset/datasets/output/sinsr_samples/RealSR --samples 9
"""

import argparse
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("-i", "--lr_dir", required=True)
    parser.add_argument("-o", "--out_dir", required=True)
    parser.add_argument("--samples", type=int, default=9, help="M (9 in the code of Adame et al.).")
    parser.add_argument("--seed", type=int, default=12345, help="Seed of sample 0 (SinSR default).")
    parser.add_argument("--sinsr", default=str(ROOT / "preset/external/SinSR"))
    parser.add_argument("--deps", default=str(ROOT / "preset/external/sinsr_deps"))
    args = parser.parse_args()

    lr_dir, out_dir = Path(args.lr_dir).resolve(), Path(args.out_dir).resolve()
    n_lr = len([p for p in lr_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    sys.path[:0] = [args.sinsr, args.deps]
    os.chdir(args.sinsr)   # the SinSR code loads its config and weights with relative paths
    # albumentations is imported by the training data code of SinSR only (SmallestMaxSize for training crops); a stub
    # avoids installing it with its dependencies (scikit-learn, ...)
    sys.modules.setdefault("albumentations", types.SimpleNamespace(SmallestMaxSize=None))
    # The basicsr copied in SinSR imports a torchvision module removed in torchvision 0.17; same function, new place
    import torchvision.transforms.functional as tvf
    sys.modules.setdefault("torchvision.transforms.functional_tensor", tvf)
    from omegaconf import OmegaConf
    from sampler import Sampler

    configs = OmegaConf.load("configs/SinSR.yaml")   # what inference.py does for --task SinSR, --scale 4, 15 steps
    configs.model.ckpt_path = "weights/SinSR_v1.pth"
    configs.diffusion.params.timestep_respacing = 15
    configs.diffusion.params.sf = 4
    configs.autoencoder.ckpt_path = "weights/autoencoder_vq_f4.pth"
    sampler = Sampler(configs, chop_size=512, chop_stride=448, chop_bs=1, use_fp16=True, seed=args.seed)
    for m in range(args.samples):
        out = out_dir / f"s{m}"
        if out.is_dir() and len(list(out.glob("*.png"))) == n_lr:
            print(f"sample {m}: already done", flush=True)
            continue
        sampler.setup_seed(args.seed + m)
        sampler.inference(lr_dir, out, bs=1, one_step=True)
        print(f"sample {m}: done", flush=True)

if __name__ == "__main__":
    main()
