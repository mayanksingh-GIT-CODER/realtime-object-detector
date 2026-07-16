from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from .geometry import clamp_detection
from .models import Detection

COLORS = {"face": (95, 225, 191), "person": (255, 154, 90)}


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        self.timestamps: deque[float] = deque(maxlen=window)

    def tick(self, now: float | None = None) -> float:
        self.timestamps.append(time.perf_counter() if now is None else now)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def blur_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    for item in detections:
        bounded = clamp_detection(item, width, height)
        region = output[bounded.y1 : bounded.y2, bounded.x1 : bounded.x2]
        if region.size == 0:
            continue
        kernel_width = max(3, (region.shape[1] // 7) | 1)
        kernel_height = max(3, (region.shape[0] // 7) | 1)
        output[bounded.y1 : bounded.y2, bounded.x1 : bounded.x2] = cv2.GaussianBlur(
            region, (kernel_width, kernel_height), 0
        )
    return output


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    fps: float = 0.0,
    privacy_mode: bool = False,
) -> np.ndarray:
    output = blur_detections(frame, detections) if privacy_mode else frame.copy()
    height, width = output.shape[:2]
    for item in detections:
        bounded = clamp_detection(item, width, height)
        color = COLORS.get(item.label, (134, 148, 255))
        cv2.rectangle(output, (bounded.x1, bounded.y1), (bounded.x2, bounded.y2), color, 2)
        label = f"{item.label} {item.confidence:.0%}"
        cv2.putText(
            output,
            label,
            (bounded.x1, max(20, bounded.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(output, (12, 12), (230, 72), (8, 12, 22), -1)
    cv2.putText(output, f"Objects: {len(detections)}", (26, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 255), 2)
    cv2.putText(output, f"FPS: {fps:.1f}", (26, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 220, 205), 2)
    return output
