"""Predict one chest X-ray from the command line.

Run from the repo root:
    python -m src.predict --image data/raw/COVID-19/xxx.png [--heatmap]

Prints the predicted class and the top-2 probabilities. --heatmap also
saves a Grad-CAM overlay next to the image (see src/gradcam.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, IMG_SIZE  # noqa: E402
from src.gradcam import make_gradcam  # noqa: E402
from src.model import preprocess_input  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def predict(image_path, model):
    img = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = preprocess_input(np.array(img, dtype=np.float32)[None, ...])
    probs = model.predict(arr, verbose=0)[0]
    order = probs.argsort()[::-1]
    return [(CLASSES[i], float(probs[i])) for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--heatmap", action="store_true")
    args = ap.parse_args()

    model = tf.keras.models.load_model(ROOT / "results" / "best_model.keras")
    ranked = predict(args.image, model)
    print(f"image: {args.image}")
    for label, p in ranked:
        print(f"  {label:<10} {p:.2%}")
    print(f"predicted: {ranked[0][0]} ({ranked[0][1]:.2%} confident)")
    if ranked[0][1] < 0.6:
        print("low confidence - do not trust this prediction on its own.")
    if args.heatmap:
        out = Path(args.image).with_suffix("").as_posix() + "_gradcam.png"
        make_gradcam(args.image, out, model)
        print(f"Grad-CAM saved to {out}")


if __name__ == "__main__":
    main()
