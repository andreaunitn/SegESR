"""
Cost probe of cluster/measure_cost.sh, loaded by Python at startup (sitecustomize) in every process started with this
folder on PYTHONPATH, so that it measures the official inference scripts as they are, with no change to their code.

COST_OUT=<file>  at exit appends one JSON line: pid, peak CUDA memory allocated by PyTorch (bytes), GPU name.
COST_COUNT=1     also the weights used at inference: the floating-point tensors held by the modules that run a forward
                 pass (parameters, buffers, plain tensor attributes, as PassionSR keeps its quantized weights) that
                 some operation reads, each counted once; captioners and text encoders count, modules only loaded and
                 tensors never read (e.g. a kept copy of the original weights) do not. And the FLOPs of matrix
                 products, convolutions and attention (torch FlopCounterMode).
                 Every tensor operation then goes through Python, much slower: a separate run, not timed.
COST_NOFLOPS=1   with COST_COUNT, parameters only (for a script the flop counter breaks).
"""

import os

if os.environ.get("COST_OUT"):
    import atexit
    import json

    import torch

    _modules = set()     # ids of the modules whose tensors are registered
    _candidates = {}     # id -> tensor held by a module that ran, kept alive so that its id is not reused
    _used = set()        # ids of the candidates some operation read
    _flops = None
    if os.environ.get("COST_COUNT"):
        from torch.utils import _pytree
        from torch.utils._python_dispatch import TorchDispatchMode

        def _register(module, args):
            if id(module) in _modules:
                return
            for m in module.modules():   # the whole subtree: a parent may read the weights of a child directly
                if id(m) in _modules:
                    continue
                _modules.add(id(m))
                tensors = [*m.parameters(recurse=False), *m.buffers(recurse=False),
                           *(v for v in vars(m).values() if isinstance(v, torch.Tensor))]
                for t in tensors:
                    if t.is_floating_point():
                        _candidates.setdefault(id(t), t)
        torch.nn.modules.module.register_module_forward_pre_hook(_register)

        class _Reads(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                for a in _pytree.tree_leaves((args, kwargs)):
                    if isinstance(a, torch.Tensor) and id(a) in _candidates:
                        _used.add(id(a))
                return func(*args, **kwargs)

        _Reads().__enter__()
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
            record["params"] = sum(_candidates[i].numel() for i in _used)
        if _flops is not None:
            record["flops"] = _flops.get_total_flops()
        with open(os.environ["COST_OUT"], "a") as f:
            f.write(json.dumps(record) + "\n")

    atexit.register(_dump)
