from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from .geometry import non_max_suppression
from .models import Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class FaceDetector:
    """OpenCV Haar cascade detector shipped with the Python package."""

    def __init__(self, min_size: int = 36) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load face cascade: {cascade_path}")
        self.min_size = min_size

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes, reject_levels, weights = self.cascade.detectMultiScale3(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_size, self.min_size),
            outputRejectLevels=True,
        )
        detections = [
            Detection(
                "face",
                float(1 / (1 + np.exp(-float(weight)))),
                int(x),
                int(y),
                int(x + width),
                int(y + height),
            )
            for (x, y, width, height), weight in zip(boxes, weights, strict=False)
        ]
        return non_max_suppression(detections)


class PersonDetector:
    """CPU-only HOG + linear SVM person detector bundled with OpenCV."""

    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(1.0, 960 / max(width, 1))
        resized = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        boxes, weights = self.hog.detectMultiScale(
            resized, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        inverse = 1 / scale
        detections = [
            Detection(
                "person",
                float(1 / (1 + np.exp(-float(weight)))),
                int(x * inverse),
                int(y * inverse),
                int((x + box_width) * inverse),
                int((y + box_height) * inverse),
            )
            for (x, y, box_width, box_height), weight in zip(boxes, weights, strict=False)
        ]
        return non_max_suppression(detections)


class CompositeDetector:
    def __init__(self, detectors: list[Detector]) -> None:
        if not detectors:
            raise ValueError("at least one detector is required")
        self.detectors = detectors

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [detection for detector in self.detectors for detection in detector.detect(frame)]


def build_detector(mode: str) -> Detector:
    options = {
        "faces": lambda: FaceDetector(),
        "people": lambda: PersonDetector(),
        "both": lambda: CompositeDetector([FaceDetector(), PersonDetector()]),
    }
    try:
        return options[mode]()
    except KeyError as exc:
        raise ValueError(f"unsupported mode: {mode}") from exc
