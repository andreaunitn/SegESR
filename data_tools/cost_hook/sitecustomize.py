"""
Cost probe of cluster/measure_cost.sh, loaded by Python at startup (sitecustomize) in every process started with this
folder on PYTHONPATH, so that it measures the official inference scripts as they are, with no change to their code.

COST_OUT=<file>  at exit appends one JSON line: pid, peak CUDA memory allocated by PyTorch (bytes), GPU name.
COST_COUNT=1     also the parameters of the modules that run a forward pass (each counted once: the networks the
                 method actually uses at inference, captioners and text encoders included, the modules only loaded
                 left out) and the FLOPs of matrix products, convolutions and attention (torch FlopCounterMode).
                 Every tensor operation then goes through Python, much slower: a separate run, not timed.
COST_NOFLOPS=1   with COST_COUNT, parameters only (for a script the flop counter breaks).
"""

import os

if os.environ.get("COST_OUT"):
    import atexit
    import json

    import torch

    _params = {}     # id -> parameter, kept alive so that a freed id is not reused by another parameter
    _flops = None
    if os.environ.get("COST_COUNT"):
        def _seen(module, args):
            for p in module.parameters(recurse=False):
                _params.setdefault(id(p), p)
        torch.nn.modules.module.register_module_forward_pre_hook(_seen)
        if not os.environ.get("COST_NOFLOPS"):
            from torch.utils.flop_counter import FlopCounterMode
            _flops = FlopCounterMode(display=False)
            _flops.__enter__()

    def _dump():
        record = {"pid": os.getpid()}
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            record["peak_bytes"] = torch.cuda.max_memory_allocated()
            record["gpu"] = torch.cuda.get_device_name()
        if os.environ.get("COST_COUNT"):
            record["params"] = sum(p.numel() for p in _params.values())
        if _flops is not None:
            record["flops"] = _flops.get_total_flops()
        with open(os.environ["COST_OUT"], "a") as f:
            f.write(json.dumps(record) + "\n")

    atexit.register(_dump)
