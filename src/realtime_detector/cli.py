from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .detectors import build_detector
from .pipeline import FpsMeter, annotate_frame


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def run(source: int | str, mode: str, privacy: bool, output: Path | None, events: Path | None) -> None:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    detector = build_detector(mode)
    meter = FpsMeter()
    writer = None
    event_file = events.open("w", encoding="utf-8") if events else None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = detector.detect(frame)
            fps = meter.tick()
            rendered = annotate_frame(frame, detections, fps=fps, privacy_mode=privacy)
            if output and writer is None:
                height, width = rendered.shape[:2]
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height)
                )
            if writer:
                writer.write(rendered)
            if event_file:
                event_file.write(json.dumps({"fps": round(fps, 2), "detections": [item.to_dict() for item in detections]}) + "\n")
            cv2.imshow("Realtime Object Detector", rendered)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        capture.release()
        if writer:
            writer.release()
        if event_file:
            event_file.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline real-time face and person detector")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--mode", choices=("faces", "people", "both"), default="both")
    parser.add_argument("--privacy", action="store_true", help="Blur detected regions")
    parser.add_argument("--output", type=Path, help="Optional annotated MP4 output")
    parser.add_argument("--events", type=Path, help="Optional JSON Lines detection log")
    args = parser.parse_args()
    run(parse_source(args.source), args.mode, args.privacy, args.output, args.events)


if __name__ == "__main__":
    main()
