from realtime_detector.models import Detection


def test_detection_dimensions_and_area() -> None:
    detection = Detection("face", 0.9, 10, 20, 40, 70)
    assert detection.width == 30
    assert detection.height == 50
    assert detection.area == 1500


def test_inverted_box_has_zero_area() -> None:
    assert Detection("face", 0.5, 20, 20, 10, 10).area == 0


def test_detection_serializes() -> None:
    payload = Detection("person", 0.75, 1, 2, 3, 4).to_dict()
    assert payload["label"] == "person"
    assert payload["confidence"] == 0.75
