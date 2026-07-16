# Deployment

## Streamlit Community Cloud

1. Fork or connect the GitHub repository.
2. Create a Streamlit app with `app.py` as the entrypoint.
3. Select Python 3.12.
4. Deploy; no secrets are required.
5. Verify upload, browser camera snapshot, all detector modes, and privacy blur.

## Container host

```bash
docker build -t visionpulse .
docker run --rm -p 8501:8501 visionpulse
```

The health endpoint is `/_stcore/health`. Limit upload size and request concurrency according to the host's CPU and memory.

## Desktop use

Run the CLI directly on the host for real-time webcam/video because GUI windows and camera device mappings vary across container runtimes.
