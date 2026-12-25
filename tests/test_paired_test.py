"""Tests for data_tools/paired_test.py. Run with: pytest tests/test_paired_test.py"""

import math

from data_tools.paired_test import compare

def test_a_constant_improvement_is_significant_and_oriented():
    a = [{"image": f"{i}", "psnr": 20.0 + i % 3, "lpips": 0.3 + 0.01 * (i % 5)} for i in range(50)]
    b = [{"image": r["image"], "psnr": r["psnr"] + 0.1 + 0.01 * (i % 2), "lpips": r["lpips"] - 0.01} for i, r in enumerate(a)]
    s = compare(a, b)
    assert s["psnr"]["b_better"] == 50 and s["psnr"]["p"] < 1e-6 and s["psnr"]["mean_diff"] > 0
    assert s["lpips"]["b_better"] == 50 and s["lpips"]["mean_diff"] < 0

def test_images_are_matched_by_name_and_nan_skipped():
    a = [{"image": "x", "psnr": 1.0}, {"image": "y", "psnr": 2.0}, {"image": "z", "psnr": float("nan")}]
    b = [{"image": "y", "psnr": 3.0}, {"image": "x", "psnr": 1.0}, {"image": "z", "psnr": 5.0}]
    s = compare(a, b)["psnr"]
    assert s["n"] == 2 and math.isclose(s["mean_diff"], 0.5) and s["b_better"] == 1 and s["a_better"] == 0
