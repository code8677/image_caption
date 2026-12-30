"""Unit tests for adaptive spatial padding, cropping, and cross-class NMS suppression."""

import pytest
import torch
from PIL import Image

from scene_understanding.detector import (
    RegionDetector,
    compute_padded_box,
    crop_region,
    filter_and_suppress_detections,
)


def test_compute_padded_box_expands_and_clamps():
    # Interior box (100, 100, 200, 200) -> w=100, h=100, pad=15 each side
    assert compute_padded_box((100, 100, 200, 200), 640, 480, padding_ratio=0.15) == (85, 85, 215, 215)
    # Near border -> clamped cleanly to [0, W] x [0, H]
    assert compute_padded_box((5, 5, 50, 50), 100, 100, padding_ratio=0.25) == (0, 0, 61, 61)
    assert compute_padded_box((80, 80, 99, 99), 100, 100, padding_ratio=0.30) == (74, 74, 100, 100)


def test_compute_padded_box_rejects_negative_ratio():
    with pytest.raises(ValueError):
        compute_padded_box((10, 10, 50, 50), 100, 100, padding_ratio=-0.1)


def test_crop_region_size_matches_padded_box():
    img = Image.new("RGB", (300, 200), color=(120, 140, 160))
    crop, padded = crop_region(img, (100, 50, 200, 150), padding_ratio=0.10)
    assert padded == (90, 40, 210, 160)
    assert crop.size == (120, 120)


def test_cross_class_nms_suppresses_overlapping_duplicate():
    # Box 0 ("dog", score 0.92) and Box 1 ("wolf"/"cat", score 0.85) heavily overlap (IoU > 0.85)
    # Box 2 ("person", score 0.78) is disjoint
    # Box 3 ("frisbee", score 0.40) is below score_threshold=0.55
    # Box 4 ("tiny", score 0.95) is below min_box_area_ratio=0.01
    boxes = torch.tensor(
        [
            [10.0, 10.0, 110.0, 110.0],
            [12.0, 12.0, 112.0, 112.0],
            [200.0, 50.0, 300.0, 180.0],
            [350.0, 50.0, 420.0, 120.0],
            [10.0, 10.0, 15.0, 15.0],
        ]
    )
    labels = torch.tensor([1, 2, 3, 4, 1])
    scores = torch.tensor([0.92, 0.85, 0.78, 0.40, 0.95])
    categories = ["__background__", "dog", "cat", "person", "frisbee"]

    dets = filter_and_suppress_detections(
        boxes=boxes,
        labels=labels,
        scores=scores,
        categories=categories,
        image_width=500,
        image_height=300,
        score_threshold=0.55,
        cross_class_nms_iou=0.65,
        min_box_area_ratio=0.01,
        max_regions=6,
        padding_ratio=0.15,
    )
    assert len(dets) == 2
    assert [d.label for d in dets] == ["dog", "person"]
    assert dets[0].score > dets[1].score


def test_compute_iou_exact():
    assert RegionDetector.compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert RegionDetector.compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert RegionDetector.compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)
