import importlib.util
import pathlib
import sys
import types

import numpy as np
import torch
from PIL import Image

def _save(path, size, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(path)

def test_sam_inputs_from_the_gt(tmp_path, monkeypatch):
    seen = []
    fake = types.ModuleType("segesr.onestep.sam2_inputs")
    fake.load_generator = lambda device: object()
    def conditions(image, generator):
        seen.append((image.size, image.getpixel((0, 0))))
        return torch.zeros(1, 1152, 32, 32), torch.zeros(1, 1, 256, 256)
    fake.conditions = conditions
    monkeypatch.setitem(sys.modules, "segesr.onestep.sam2_inputs", fake)
    spec = importlib.util.spec_from_file_location("segesr_test_entry", pathlib.Path(__file__).parents[1] / "test.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    _save(tmp_path / "hr" / "a.png", (512, 512), 200)
    model_input = Image.new("RGB", (256, 256), (10, 10, 10))
    entry.sam_inputs(model_input, "lr/a.png", tmp_path / "cache_hr", [None], "cpu", torch.float32, tmp_path / "hr")
    entry.sam_inputs(model_input, "lr/a.png", tmp_path / "cache_lr", [None], "cpu", torch.float32)
    assert seen == [((256, 256), (200, 200, 200)), ((256, 256), (10, 10, 10))]   # GT resized to the input, then LR
    assert (tmp_path / "cache_hr" / "a.pt").exists() and (tmp_path / "cache_lr" / "a.pt").exists()
