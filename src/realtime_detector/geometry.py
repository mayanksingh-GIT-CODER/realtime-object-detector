from __future__ import annotations

from .models import Detection


def intersection_over_union(left: Detection, right: Detection) -> float:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = left.area + right.area - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(
    detections: list[Detection], threshold: float = 0.4
) -> list[Detection]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
        overlaps_same_class = any(
            candidate.label == accepted.label
            and intersection_over_union(candidate, accepted) > threshold
            for accepted in kept
        )
        if not overlaps_same_class:
            kept.append(candidate)
    return kept


def clamp_detection(detection: Detection, width: int, height: int) -> Detection:
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    return Detection(
        label=detection.label,
        confidence=detection.confidence,
        x1=max(0, min(width - 1, detection.x1)),
        y1=max(0, min(height - 1, detection.y1)),
        x2=max(0, min(width, detection.x2)),
        y2=max(0, min(height, detection.y2)),
    )
