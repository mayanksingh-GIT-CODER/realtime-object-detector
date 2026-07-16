# Contributing

1. Create a focused branch from `main`.
2. Install `requirements-dev.txt` with Python 3.11 or 3.12.
3. Add tests for geometry, detector, or rendering behavior changes.
4. Run `ruff check src tests app.py` and `python -m pytest -q`.
5. Test webcam changes on a real device and document the environment.

Do not commit recorded faces, private video, model files without a redistribution license, or benchmark data without consent.
