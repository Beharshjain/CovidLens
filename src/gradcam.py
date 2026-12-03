"""Grad-CAM: show *where* the model was looking.

Takes the last convolutional block of VGG19 (block5_conv4), takes the
gradient of the predicted class score with respect to that feature map,
and uses it to weight the feature maps into a heatmap. The heatmap is
overlaid on the original X-ray. If the hot region sits on the lungs,
the prediction is at least looking at the right anatomy; if it sits on
a corner label or the image border, the prediction is not trustworthy
even when the confidence is high.

Run from the repo root:
    python -m src.gradcam --image data/raw/COVID-19/xxx.png --out results/gradcam_sample.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, IMG_SIZE  # noqa: E402
from src.model import preprocess_input  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_model():
    return tf.keras.models.load_model(RESULTS / "best_model.keras")


def gradcam(model, img_array, class_idx):
    # Build the gradient model from the layers, not from model.input /
    # model.output: a Sequential model that has never been called has
    # neither, and this way also works on a freshly built model.
    base = model.layers[0]
    last_conv = base.get_layer("block5_conv4")
    conv_model = tf.keras.models.Model(base.input, last_conv.output)
    with tf.GradientTape() as tape:
        conv_out = conv_model(img_array)
        x = model.layers[1](conv_out)  # GlobalAveragePooling
        for layer in model.layers[2:]:
            x = layer(x)
        preds = x
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1)).numpy()
    heatmap = np.tensordot(conv_out[0].numpy(), weights, axes=(2, 0))
    heatmap = np.maximum(heatmap, 0)
    heatmap /= heatmap.max() + 1e-8
    return heatmap


def overlay(original, heatmap, alpha=0.45):
    import matplotlib.cm as cm
    heat = np.uint8(255 * heatmap)
    colour = cm.jet(heat)[..., :3]  # drop the alpha channel
    colour = (colour * 255).astype(np.uint8)
    colour = np.array(Image.fromarray(colour).resize(original.size))
    blended = ((1 - alpha) * np.array(original) + alpha * colour).astype(np.uint8)
    return Image.fromarray(blended)


def make_gradcam(image_path, out_path, model=None):
    model = model or load_model()
    original = Image.open(image_path).convert("RGB")
    resized = original.resize((IMG_SIZE, IMG_SIZE))
    arr = preprocess_input(np.array(resized, dtype=np.float32)[None, ...])
    probs = model.predict(arr, verbose=0)[0]
    class_idx = int(probs.argmax())
    heat = gradcam(model, arr, class_idx)
    heat_img = Image.fromarray(np.uint8(255 * heat)).resize(original.size)
    out = overlay(original, np.array(heat_img) / 255.0)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    return CLASSES[class_idx], float(probs[class_idx]), dict(zip(CLASSES, probs.round(4).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=str(RESULTS / "gradcam_sample.png"))
    args = ap.parse_args()
    label, conf, probs = make_gradcam(args.image, args.out)
    print(f"predicted: {label} ({conf:.2%})  -> {args.out}")
    print(probs)


if __name__ == "__main__":
    main()
