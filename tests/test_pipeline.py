import numpy as np
import pytest

from realtime_detector.models import Detection
from realtime_detector.pipeline import FpsMeter, annotate_frame, blur_detections


def test_fps_meter_calculates_rate() -> None:
    meter = FpsMeter(window=5)
    assert meter.tick(10.0) == 0
    assert meter.tick(10.5) == pytest.approx(2.0)


def test_fps_meter_validates_window() -> None:
    with pytest.raises(ValueError):
        FpsMeter(window=1)


def test_annotation_preserves_shape_and_input() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    original = frame.copy()
    rendered = annotate_frame(frame, [Detection("face", 0.9, 20, 20, 80, 90)])
    assert rendered.shape == frame.shape
    assert np.array_equal(frame, original)
    assert not np.array_equal(rendered, frame)


def test_blur_changes_textured_region() -> None:
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
    blurred = blur_detections(frame, [Detection("face", 1, 10, 10, 70, 70)])
    assert not np.array_equal(blurred[10:70, 10:70], frame[10:70, 10:70])
    assert np.array_equal(blurred[:8, :8], frame[:8, :8])
