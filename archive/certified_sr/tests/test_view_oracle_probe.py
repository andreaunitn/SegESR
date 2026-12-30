import numpy as np
from PIL import Image

from view_oracle_probe import MODELS, VIEWS, image_stats

def test_a_view_equal_to_the_gt_is_recovered_and_the_null_is_not(tmp_path):
    rng = np.random.default_rng(0)
    gt = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    noise = lambda: (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    for f, img in [("hr", gt), ("sr", noise()), ("tta1", gt)] + [(v, noise()) for v in VIEWS[1:] + MODELS]:
        (tmp_path / f).mkdir()
        Image.fromarray(img).save(tmp_path / f / "x.png")
    s = image_stats(tmp_path, "x.png", np.random.default_rng(1))
    assert s["invented"].all() and (s["best_views"] > 0.99).all()
    assert (s["null_views"] < 0.5).mean() > 0.9 and (s["best_models"] < 0.5).all()
