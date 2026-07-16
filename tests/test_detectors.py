import pytest

from realtime_detector.detectors import (
    CompositeDetector,
    FaceDetector,
    PersonDetector,
    build_detector,
)


def test_build_detector_modes() -> None:
    assert isinstance(build_detector("faces"), FaceDetector)
    assert isinstance(build_detector("people"), PersonDetector)
    assert isinstance(build_detector("both"), CompositeDetector)


def test_build_detector_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        build_detector("cars")


def test_composite_requires_detector() -> None:
    with pytest.raises(ValueError):
        CompositeDetector([])
