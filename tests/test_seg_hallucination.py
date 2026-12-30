"""
Tests for the segmentation-based hallucination metrics (data_tools/seg_hallucination.py), without the segmenters.

Run with: pytest tests/test_seg_hallucination.py
"""

import numpy as np
import pytest

from data_tools.seg_hallucination import average, masks_to_partition, overlap, partition_metrics, semantic_metrics

def partition(size=100):
    """Four quadrants, labels 1-4."""

    labels = np.ones((size, size), np.int32)
    labels[:, size // 2:] = 2
    labels[size // 2:] += 2
    return labels

def test_the_smallest_mask_covering_a_pixel_wins():
    big = np.zeros((10, 10), bool)
    big[:, :] = True
    small = np.zeros((10, 10), bool)
    small[2:4, 2:4] = True
    labels = masks_to_partition([small, big], (10, 10))
    assert len(np.unique(labels)) == 2
    assert (labels[2:4, 2:4] != labels[0, 0]).all() and labels[0, 0] != 0

def test_pixels_without_a_mask_are_left_out():
    mask = np.zeros((10, 10), bool)
    mask[:5] = True
    labels = masks_to_partition([mask], (10, 10))
    assert (labels[5:] == 0).all() and (labels[:5] == 1).all()

def test_overlap_counts_the_label_pairs():
    a = np.array([[0, 1], [1, 2]])
    b = np.array([[1, 1], [0, 1]])
    counts = overlap(a, b)
    assert counts.sum() == 4 and counts[1, 1] == 1 and counts[1, 0] == 1 and counts[2, 1] == 1 and counts[0, 1] == 1

def test_the_same_partition_is_perfect_whatever_the_label_numbers():
    gt = partition()
    m = partition_metrics(gt, 5 - gt)
    assert m == {"seg_recall": 1.0, "seg_precision": 1.0, "seg_f": 1.0, "lost_area": 0.0, "invented_area": 0.0,
                 "covering": 1.0}

def test_an_invented_segment_lowers_the_precision_only():
    gt = partition()
    sr = gt.copy()
    sr[10:20, 10:20] = 9   # 1% of the image, inside the first quadrant (which stays found)
    m = partition_metrics(gt, sr)
    assert m["seg_recall"] == 1.0 and m["seg_precision"] == pytest.approx(4 / 5)
    assert m["invented_area"] == pytest.approx(0.01) and m["lost_area"] == 0.0

def test_a_merged_segment_is_lost():
    gt = partition()
    sr = gt.copy()
    sr[sr == 2] = 1   # the top half is one region: quadrants 1 and 2 have IoU 0.5 with it
    m = partition_metrics(gt, sr, iou_threshold=0.6)
    assert m["seg_recall"] == pytest.approx(2 / 4) and m["lost_area"] == pytest.approx(0.5)
    assert m["seg_precision"] == pytest.approx(2 / 3) and m["invented_area"] == pytest.approx(0.5)
    assert m["covering"] == pytest.approx(0.25 * (0.5 + 0.5 + 1 + 1))

def test_segments_below_the_minimum_area_are_ignored():
    gt = partition()
    sr = gt.copy()
    sr[0, 0] = 9
    assert partition_metrics(gt, sr, min_area=0.001)["seg_precision"] == 1.0

def test_an_unsegmented_gt_gives_nan_recall_and_no_crash():
    m = partition_metrics(np.zeros((10, 10), np.int32), partition(10))
    assert np.isnan(m["seg_recall"]) and np.isnan(m["covering"]) and m["seg_precision"] == 0.0

def test_semantic_metrics_count_class_flips_and_invented_classes():
    gt = np.zeros((10, 10), np.int32)
    gt[:, 5:] = 3
    sr = gt.copy()
    sr[:, 8:] = 7   # 20% of the pixels change class, to a class not in the GT
    m = semantic_metrics(gt, sr)
    assert m["sem_acc"] == pytest.approx(0.8)
    assert m["sem_miou"] == pytest.approx((1 + 0.6 + 0) / 3)
    assert semantic_metrics(gt, gt) == {"sem_acc": 1.0, "sem_miou": 1.0}

def test_average_skips_nan_and_the_image_name():
    assert average([{"image": "a", "x": 1.0}, {"image": "b", "x": np.nan}, {"image": "c", "x": 3.0}]) == {"x": 2.0}
