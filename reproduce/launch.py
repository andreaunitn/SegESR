"""
Runs an official test script from its own code folder, with stand-ins for modules that our environments lack or that
moved, so that the official code runs unchanged:
    python reproduce/launch.py [--stub name ...] [--path dir ...] <code dir> <script, relative to it> [script arguments]

- The working directory becomes <code dir> and it goes first on sys.path (the official scripts import their modules
  and read configs and weights relative to it); every --path goes after it (e.g. a folder of extra packages).
- torchvision.transforms.functional_tensor, removed in torchvision 0.17 and still imported by the basicsr copies of
  ResShift, SinSR and BiMaCoSR, points to torchvision.transforms.functional (same functions).
- --torch-typing: torch.Tuple and friends point to the typing ones (older torch exported them; DiffBIR annotates
  with torch.Tuple, evaluated when its module is imported).
- --stub <module>: an empty module stands in for <module>, for imports that only training or evaluation code uses
  (e.g. albumentations in the ResShift data code, the evaluate module that BiMaCoSR runs after the outputs are saved).
  The attribute evaluate of a stub is a no-op function, everything else is None.
"""

import argparse
import os
import runpy
import sys
import types


class Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "evaluate":
            return lambda *args, **kwargs: None
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--stub", action="append", default=[], help="module replaced by an empty one")
    parser.add_argument("--path", action="append", default=[], help="folder added to sys.path after the code folder")
    parser.add_argument("--torch-typing", action="store_true", help="torch.Tuple, torch.List, ... from typing")
    parser.add_argument("code_dir")
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script_args = args.script_args

    code_dir = os.path.abspath(args.code_dir)
    os.chdir(code_dir)
    sys.path[:0] = [code_dir] + [os.path.abspath(p) for p in args.path]
    try:
        import torchvision.transforms.functional as tvf
        sys.modules.setdefault("torchvision.transforms.functional_tensor", tvf)
    except ImportError:
        pass
    if args.torch_typing:
        import typing
        import torch
        for name in ("Tuple", "List", "Dict", "Optional", "Union", "Any"):
            if not hasattr(torch, name):
                setattr(torch, name, getattr(typing, name))
    for name in args.stub:
        sys.modules[name] = Stub(name)
    sys.argv = [args.script] + script_args
    runpy.run_path(args.script, run_name="__main__")


if __name__ == "__main__":
    main()
