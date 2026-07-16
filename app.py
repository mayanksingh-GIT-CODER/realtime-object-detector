from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from realtime_detector.detectors import build_detector
from realtime_detector.pipeline import annotate_frame

st.set_page_config(page_title="VisionPulse", page_icon="◉", layout="wide")
st.markdown(
    """
    <style>
    .stApp {background: radial-gradient(circle at 15% 0%, #17233f, transparent 32%), #070b13; color:#eef3ff}
    [data-testid="stHeader"] {background: transparent}
    .hero {padding:2.2rem 0 1.2rem}.hero small {color:#62dfc5;letter-spacing:.15em;font-weight:700}
    .hero h1 {font-size:3.8rem;line-height:1;margin:.6rem 0;background:linear-gradient(90deg,#fff,#9fb0d5);-webkit-background-clip:text;color:transparent}
    .hero p {color:#9ca9c6;font-size:1.05rem;max-width:760px;line-height:1.7}
    .metric-card {border:1px solid #2a3857;border-radius:14px;padding:1rem;background:#0e1626}
    </style>
    <div class="hero"><small>LOCAL COMPUTER VISION</small><h1>VisionPulse</h1><p>Detect faces and people without uploading images to a remote model. Choose an input, inspect detections, and enable privacy blur before sharing results.</p></div>
    """,
    unsafe_allow_html=True,
)

controls, canvas = st.columns([0.34, 0.66], gap="large")
with controls:
    st.subheader("Detection controls")
    mode = st.selectbox("Detector", ("faces", "people", "both"), index=2)
    privacy = st.toggle("Privacy blur", value=False)
    source_kind = st.radio("Input", ("Upload image", "Camera snapshot"))
    uploaded = (
        st.file_uploader("PNG or JPEG", type=("png", "jpg", "jpeg"))
        if source_kind == "Upload image"
        else st.camera_input("Take a photo")
    )
    st.caption("Processing stays inside this Streamlit process. The application does not persist images.")

with canvas:
    if uploaded is None:
        st.info("Add an image or camera snapshot to run the offline detector.")
    else:
        rgb = np.array(Image.open(uploaded).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        with st.spinner("Running OpenCV detectors…"):
            detections = build_detector(mode).detect(bgr)
            annotated = annotate_frame(bgr, detections, privacy_mode=privacy)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        face_count = sum(item.label == "face" for item in detections)
        person_count = sum(item.label == "person" for item in detections)
        first, second, third = st.columns(3)
        first.metric("Total detections", len(detections))
        second.metric("Faces", face_count)
        third.metric("People", person_count)
        if detections:
            st.dataframe([item.to_dict() for item in detections], use_container_width=True)
