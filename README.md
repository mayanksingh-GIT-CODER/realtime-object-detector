# VisionPulse — Real-Time Object Detector

[![CI](https://github.com/mayanksingh-GIT-CODER/realtime-object-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/mayanksingh-GIT-CODER/realtime-object-detector/actions/workflows/ci.yml)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An offline-first computer-vision application for detecting faces and people from a webcam, video, uploaded image, or browser camera snapshot. It includes a desktop real-time pipeline, a deployable Streamlit demo, privacy blur, annotated video export, and structured detection logs.

![Architecture](assets/architecture.svg)

## What makes it portfolio-ready

- A runnable product, not only an inference notebook
- Two model paths bundled with OpenCV: Haar cascade faces and HOG/SVM people
- Webcam/video CLI with FPS overlay and graceful resource cleanup
- Browser demo with upload and camera capture
- Class-aware non-maximum suppression implemented and tested
- Privacy mode that blurs detected regions before display or export
- Optional annotated MP4 and JSON Lines event output
- 16 automated unit and component tests
- Docker, CI, typed package metadata, and deployment instructions

## Detection modes

| Mode | Method | Best use |
|---|---|---|
| `faces` | Haar cascade | Fast frontal-face detection on CPU |
| `people` | HOG + linear SVM | Full-body pedestrian detection |
| `both` | Composite detector | General demo and privacy workflows |

These classical baselines require no weight download, GPU, API key, or cloud account. The detector protocol is intentionally modular so a YOLO/ONNX implementation can be added later behind the same interface.

## Architecture

```text
webcam / video / image
          |
          v
 OpenCV preprocessing
          |
   +------+------+
   |             |
 Haar face    HOG person
   |             |
   +------+------+
          v
 class-aware NMS -> privacy blur -> annotations -> display/export/events
```

See [architecture.md](docs/architecture.md) for design decisions.

## Installation

Python 3.11 or 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

## Desktop real-time demo

```powershell
visionpulse --source 0 --mode both
```

Press `Q` or `Esc` to exit.

Useful options:

```powershell
# Run on a video and save annotated output
visionpulse --source input.mp4 --mode people --output output.mp4

# Blur detections and emit machine-readable events
visionpulse --source 0 --privacy --events detections.jsonl
```

## Browser demo

```powershell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), then upload an image or use the browser camera snapshot. Images are processed in memory and application code does not persist them.

## Docker

The Docker image serves the browser demo. Desktop webcam windows should run natively because GUI and device passthrough differ across hosts.

```bash
docker build -t visionpulse .
docker run --rm -p 8501:8501 visionpulse
```

## Testing

```powershell
ruff check src tests app.py
python -m pytest -q
```

The suite covers geometry, non-maximum suppression, bounding-box clamping, privacy blur, annotation immutability, FPS calculation, detector construction, and serialization.

## Deployment

The repository can be deployed directly on Streamlit Community Cloud with `app.py` as the entrypoint. The included Dockerfile works on any container host. See [deployment.md](docs/deployment.md).

## Privacy and responsible use

- Detection runs locally inside the process; there is no remote inference call.
- No recognition, identity matching, demographic inference, or tracking is implemented.
- Privacy blur is opt-in and should be verified before sharing output.
- Classical detectors can miss people or produce false positives; never use this project for safety or access-control decisions.

Read the complete [privacy notes](docs/privacy.md).

## Repository structure

```text
realtime-object-detector/
|-- src/realtime_detector/  # detectors, geometry, pipeline, CLI
|-- tests/                  # automated tests
|-- app.py                  # Streamlit browser demo
|-- assets/                 # architecture diagram
|-- docs/                   # design, deployment, privacy
|-- .github/workflows/      # CI
`-- Dockerfile
```

## Roadmap

- Add a YOLOv8 ONNX detector behind the existing protocol
- Add centroid tracking and entry/exit counting
- Add downloadable browser results and benchmark reports
- Record a demo GIF with multiple lighting conditions
- Add quantized edge-device benchmarks

## Author

**Mayank Singh** — aspiring AI Engineer focused on computer vision, automation, and deployable AI products.

- GitHub: [@mayanksingh-GIT-CODER](https://github.com/mayanksingh-GIT-CODER)
- Email: [mayanksingh.mie@gmail.com](mailto:mayanksingh.mie@gmail.com)

## License

[MIT](LICENSE)
