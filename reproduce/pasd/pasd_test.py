"""
PASD (ECCV 2024, multi-step: pixel-aware ControlNet on SD 1.5, 20 steps) through its official test_pasd.py, unchanged.
Its main() calls enable_xformers_memory_efficient_attention() on its UNet and ControlNet and stops when xformers is
missing; our container has no xformers, so these calls become no-ops and the models keep the PyTorch
scaled-dot-product attention of diffusers (same result up to numerics). All arguments go to test_pasd.py.
Runs from the PASD code folder:  cd preset/external/PASD && python <repo>/reproduce/pasd/pasd_test.py <arguments>
"""

import os
import runpy
import sys

import diffusers.utils.import_utils as import_utils
from diffusers import DiffusionPipeline
from diffusers.models.modeling_utils import ModelMixin

import_utils.is_xformers_available = lambda: True
for cls in (ModelMixin, DiffusionPipeline):   # PASD's own UNet and ControlNet classes derive from ModelMixin
    cls.enable_xformers_memory_efficient_attention = lambda self, *a, **k: None

sys.path.insert(0, os.getcwd())
sys.argv = ["test_pasd.py"] + sys.argv[1:]
runpy.run_path("test_pasd.py", run_name="__main__")
