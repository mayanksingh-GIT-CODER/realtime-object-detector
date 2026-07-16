import pytest

from realtime_detector.geometry import (
    clamp_detection,
    intersection_over_union,
    non_max_suppression,
)
from realtime_detector.models import Detection


def box(label: str = "face", score: float = 0.9, offset: int = 0) -> Detection:
    return Detection(label, score, offset, offset, 100 + offset, 100 + offset)


def test_identical_boxes_have_full_iou() -> None:
    assert intersection_over_union(box(), box()) == pytest.approx(1.0)


def test_disjoint_boxes_have_zero_iou() -> None:
    assert intersection_over_union(box(), box(offset=200)) == 0


def test_nms_keeps_highest_confidence_overlap() -> None:
    kept = non_max_suppression([box(score=0.5), box(score=0.95, offset=4)])
    assert len(kept) == 1
    assert kept[0].confidence == 0.95


def test_nms_keeps_different_classes() -> None:
    kept = non_max_suppression([box("face"), box("person")])
    assert len(kept) == 2


def test_nms_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError):
        non_max_suppression([], 1.2)


def test_clamp_bounds_coordinates() -> None:
    result = clamp_detection(Detection("face", 1, -5, -4, 120, 90), 100, 80)
    assert (result.x1, result.y1, result.x2, result.y2) == (0, 0, 100, 80)
