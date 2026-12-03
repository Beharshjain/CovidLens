"""CovidLens - Streamlit demo.

Run from the repo root:
    streamlit run app/app.py

Upload a chest X-ray and get the predicted class, confidence bars for
all four classes, and a Grad-CAM overlay showing where the model looked.
Research demo only - not a medical device, not for diagnosis.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, PROJECT_NAME  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title=PROJECT_NAME, layout="centered")
st.title(PROJECT_NAME)
st.write("4-Class Chest X-Ray Classifier - COVID-19, Pneumonia, TB, Normal - with VGG19 + Grad-CAM")

uploaded = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info("Upload an X-ray to see a prediction. Try one from data/raw/ to test it.")
    st.stop()

import numpy as np
import tensorflow as tf
from PIL import Image

from src.gradcam import make_gradcam
from src.model import preprocess_input
from src.config import IMG_SIZE

model_path = ROOT / "results" / "best_model.keras"
if not model_path.exists():
    st.error("No trained model found. Run `python -m src.train` first, then `python -m src.evaluate`.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
st.image(image, caption="Uploaded X-ray", use_container_width=True)

arr = preprocess_input(np.array(image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)[None, ...])
model = tf.keras.models.load_model(model_path)
probs = model.predict(arr, verbose=0)[0]
order = probs.argsort()[::-1]

st.subheader(f"Prediction: {CLASSES[order[0]]} ({probs[order[0]]:.1%} confident)")
for i in order:
    st.write(f"{CLASSES[i]}: {probs[i]:.1%}")
    st.progress(float(probs[i]))
if probs[order[0]] < 0.6:
    st.warning("Low confidence - this prediction should not be trusted on its own.")

st.subheader("Where did the model look? (Grad-CAM)")
tmp = ROOT / "results" / "_upload_gradcam.png"
# save the upload so Grad-CAM can read it from disk
tmp_src = ROOT / "results" / "_upload.png"
image.save(tmp_src)
label, conf, _ = make_gradcam(str(tmp_src), str(tmp), model)
st.image(str(tmp), caption=f"Grad-CAM for {label} - hot areas drove the prediction", use_container_width=True)

st.caption("Research and education only. This is not a medical device and must not be used to diagnose or treat anyone.")
