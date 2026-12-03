"""Evaluate the trained model on the held-out test set.

Run from the repo root (after src/train.py):
    python -m src.evaluate

Writes results/classification_report.txt, results/confusion_matrix.png
and results/metrics.json. The test set is touched exactly once, here -
never during training or model selection.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BATCH_SIZE, CLASSES, IMG_SIZE  # noqa: E402
from src.model import preprocess  # noqa: E402
from src.train import load_split, make_ds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    model = tf.keras.models.load_model(RESULTS / "best_model.keras")
    paths, y_true = load_split("test")
    print(f"test set: {len(y_true)} images")
    probs = model.predict(make_ds(paths, y_true, training=False), verbose=1)
    y_pred = probs.argmax(axis=1)

    report = classification_report(
        y_true, y_pred, target_names=CLASSES, digits=4)
    print(report)
    (RESULTS / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix - test set")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    acc = float((y_pred == y_true).mean())
    metrics = {
        "test_n": int(len(y_true)),
        "test_accuracy": round(acc, 4),
        "per_class": {
            cls: {
                "support": int((y_true == i).sum()),
                "correct": int(((y_true == i) & (y_pred == i)).sum()),
            }
            for i, cls in enumerate(CLASSES)
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
