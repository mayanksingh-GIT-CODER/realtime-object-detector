# Architecture

## Detector protocol

Every detector implements `detect(frame) -> list[Detection]`. The `Detection` value object carries a label, confidence, and pixel coordinates. `CompositeDetector` makes the pipeline independent of how many models run.

## Processing path

1. OpenCV reads a BGR frame from camera, video, or decoded browser image.
2. The selected detector performs grayscale face detection, HOG person detection, or both.
3. Class-aware non-maximum suppression removes duplicate boxes without suppressing overlapping different classes.
4. Coordinates are clamped to frame boundaries.
5. Privacy blur optionally transforms each detected region.
6. Labels, confidence, object count, and rolling FPS are rendered.
7. The CLI can display, encode MP4, and append JSON Lines events.

## Design choices

- **Offline baselines:** both models ship with OpenCV, eliminating keys and weight downloads.
- **Pure geometry:** IoU and NMS are unit-testable without camera hardware.
- **Input immutability:** rendering functions copy frames so callers retain originals.
- **Adapter boundary:** a future ONNX detector can implement the same protocol.
- **No identity layer:** the system detects regions but never recognizes people.
