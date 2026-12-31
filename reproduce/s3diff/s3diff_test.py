"""
S3Diff (ECCV 2024, one-step SD-Turbo with degradation-guided LoRA) on a folder of LR images: the official
src/inference_s3diff.py with its README arguments, and two changes outside the model:
- the LR folder goes into a copy of configs/sr_test.yaml (validation.lr_path), which the official script reads;
- the evaluate() it runs at the end (pyiqa, lpips, FID) is replaced by a no-op, and pyiqa, lpips and clip, imported
  only for it, by empty modules: we score the outputs with data_tools/metrics.py.
Runs from the S3Diff code folder:
    cd preset/external/S3Diff && python <repo>/reproduce/s3diff/s3diff_test.py -i <LR dir> -o <output dir> \
        --sd_path <sd-turbo> --pretrained_path <s3diff.pkl>
"""

import argparse
import os
import sys
import tempfile
import types

from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("-i", "--input_dir", required=True)
    parser.add_argument("-o", "--output_dir", required=True)
    parser.add_argument("--sd_path", required=True)
    parser.add_argument("--pretrained_path", required=True)
    args = parser.parse_args()

    config = OmegaConf.load("configs/sr_test.yaml")
    config.validation.lr_path = os.path.abspath(args.input_dir)
    config_file = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    OmegaConf.save(config, config_file.name)

    import torchvision.transforms.functional as tvf   # moved in torchvision 0.17, still imported by its basicsr copy
    sys.modules.setdefault("torchvision.transforms.functional_tensor", tvf)
    for name in ("pyiqa", "lpips", "clip"):
        sys.modules[name] = types.ModuleType(name)
    sys.path[:0] = [os.path.abspath("src"), os.getcwd()]   # its modules import from both
    import inference_s3diff as s3diff
    s3diff.evaluate = lambda *a, **k: []
    official = s3diff.parse_args_paired_testing([
        "--sd_path", args.sd_path, "--de_net_path", "assets/mm-realsr/de_net.pth",
        "--pretrained_path", args.pretrained_path, "--output_dir", args.output_dir, "--align_method", "wavelet",
        "--base_config", config_file.name])
    official.report_to = None   # no experiment tracker (the default, wandb, is for training)
    s3diff.main(official)
    os.unlink(config_file.name)


if __name__ == "__main__":
    main()
