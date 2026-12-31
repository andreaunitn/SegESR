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
                 With COST_COUNT also the storage of those weights in bits (weight_bits_all), each at the precision of the
                 method once deployed: the weight of a quantized layer at its bits, with one fp16 scale per output
                 channel; every other tensor fp16, whatever precision the script runs in. Quantized layers:
                 cost_weight_bits on the module (set by our test.py, segesr/binary.py and segesr/lowbit.py: weights
                 unpacked into ordinary layers), PassionSR QuantLayer (weight_quantizer_0.quant_bits, when
                 use_weight_quant), BiMaCoSR Binary* layers (1 bit).
                 A text encoder (class name with TextModel, TextEncoder, CLIPEmbedder, T5Encoder) is listed in
                 text_encoders with the storage of its weights (bits) and a hash of each distinct output (signatures):
                 cluster/measure_cost.sh compares a run on one image with a run on two, and an encoder whose outputs
                 the second image leaves unchanged has a fixed prompt (e.g. the empty one): its output is a constant,
                 stored once, and data_tools/cost_summary.py leaves it out of the storage. params and flops keep
                 everything.
COST_NOFLOPS=1   with COST_COUNT, parameters only (for a script the flop counter breaks).
"""

import os

if os.environ.get("COST_OUT"):
    import atexit
    import hashlib
    import json

    import torch

    _modules = set()     # ids of the modules whose tensors are registered
    _candidates = {}     # id -> tensor held by a module that ran, kept alive so that its id is not reused
    _owners = {}         # id -> the module that holds the tensor itself (not through a child)
    _texts = {}          # id -> [text encoder module, set of hashes of its outputs], in the order of first call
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
                        _owners.setdefault(id(t), m)
        torch.nn.modules.module.register_module_forward_pre_hook(_register)

        _TEXT = ("TextModel", "TextEncoder", "CLIPEmbedder", "T5Encoder")

        def _signature(value):
            """Comparable summary of an output: integers exactly, floats rounded (GPU kernels may differ in the last
            bits between two runs of the same input) on a strided sample plus the mean."""
            if isinstance(value, torch.Tensor):
                t = value.detach()
                if not t.is_floating_point():
                    return (tuple(t.shape), t.cpu().numpy().tobytes() if t.numel() <= 100_000 else float(t.double().sum()))
                flat = t.double().flatten()
                sample = flat[::max(1, flat.numel() // 64)][:64]
                return (tuple(t.shape), round(float(flat.mean()), 4), tuple(round(float(v), 3) for v in sample))
            if isinstance(value, (str, int, float, bool, type(None))):
                return value
            if isinstance(value, (list, tuple)):
                return tuple(_signature(v) for v in value)
            if isinstance(value, dict):
                return tuple(sorted((str(k), _signature(v)) for k, v in value.items()))
            return type(value).__name__

        def _text_outputs(module, args, output):
            if any(k in type(module).__name__ for k in _TEXT):
                entry = _texts.setdefault(id(module), [module, set()])
                entry[1].add(hashlib.md5(repr(_signature(output)).encode()).hexdigest()[:16])
        torch.nn.modules.module.register_module_forward_hook(_text_outputs)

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

    def _quant_bits(module):
        """Bits of the weight of a quantized layer, None for a full-precision one."""
        bits = getattr(module, "cost_weight_bits", None)
        if bits is not None:
            return int(bits)
        quantizer = getattr(module, "weight_quantizer_0", None)
        if quantizer is not None and getattr(module, "use_weight_quant", False):
            return int(quantizer.quant_bits)
        if type(module).__name__.startswith("Binary"):
            return 1
        return None

    def _storage_bits(i):
        t, owner = _candidates[i], _owners.get(i)
        bits = _quant_bits(owner) if owner is not None and t is getattr(owner, "weight", None) else None
        if bits is None or bits >= 16:
            return 16 * t.numel()
        return bits * t.numel() + 16 * t.shape[0]   # the codes, and one fp16 scale per output channel

    def _dump():
        record = {"pid": os.getpid()}
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            record["peak_bytes"] = torch.cuda.max_memory_allocated()
            record["gpu"] = torch.cuda.get_device_name()
        if os.environ.get("COST_COUNT"):
            record["params"] = sum(_candidates[i].numel() for i in _used)
            record["weight_bits_all"] = sum(_storage_bits(i) for i in _used)
            encoders = []
            for module, outputs in _texts.values():
                inner = any(module is not other and any(m is module for m in other.modules())
                            for other, _ in _texts.values())
                if inner:   # inside another text encoder (e.g. its transformer): counted with it
                    continue
                ids = {id(t) for m in module.modules()
                       for t in [*m.parameters(recurse=False), *m.buffers(recurse=False),
                                 *(v for v in vars(m).values() if isinstance(v, torch.Tensor))]} & _used
                encoders.append({"class": type(module).__name__, "params": sum(_candidates[i].numel() for i in ids),
                                 "bits": sum(_storage_bits(i) for i in ids), "signatures": sorted(outputs)})
            record["text_encoders"] = encoders
        if _flops is not None:
            record["flops"] = _flops.get_total_flops()
        with open(os.environ["COST_OUT"], "a") as f:
            f.write(json.dumps(record) + "\n")

    atexit.register(_dump)
