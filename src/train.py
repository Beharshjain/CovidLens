"""Train CovidLens.

Run from the repo root:
    python -m src.train [--epochs N] [--limit-per-class N]

Reads data/splits/*.csv (built by src/data_prep.py), trains only the
custom head on top of frozen VGG19, and saves:
  results/best_model.keras   - best checkpoint on val accuracy
  results/history.csv        - loss/accuracy per epoch
  results/training_curves.png
  results/classification_report.txt + results/confusion_matrix.png
  results/metrics.json       - test metrics, written by src/evaluate.py

Class weights are used because the classes are imbalanced (Normal is
much bigger than Pneumonia). Early stopping on val loss stops the run
before the head starts memorising.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BATCH_SIZE, CLASSES, EPOCHS, IMG_SIZE  # noqa: E402
from src.model import build_model, preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_split(name, limit=None):
    df = pd.read_csv(ROOT / "data" / "splits" / f"{name}.csv")
    if limit:
        # keep the per-class balance when cutting the set down
        df = df.groupby("label").head(limit).reset_index(drop=True)
    paths = df["filepath"].tolist()
    labels = [CLASSES.index(l) for l in df["label"]]
    return paths, np.array(labels)


def make_ds(paths, labels, training):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        if training:
            # horizontal flip only: a chest X-ray flipped left-right is
            # still a valid chest X-ray. Vertical flip or rotation would
            # put the heart on the wrong side / upside down, which never
            # happens in a real scan.
            img = tf.image.random_flip_left_right(img)
        return preprocess(img, label)

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(1024, seed=42)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit-per-class", type=int, default=None,
                    help="cap images per class (pilot runs on a small CPU box)")
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(42)  # same head init + shuffling every run

    t0 = time.time()
    train_p, train_y = load_split("train", args.limit_per_class)
    val_p, val_y = load_split("val", args.limit_per_class)
    print(f"train {len(train_y)}  val {len(val_y)}  (limit={args.limit_per_class})")

    # rarer classes count more, so the model cannot just learn "Normal"
    weights = compute_class_weight("balanced", classes=np.arange(4), y=train_y)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    print("class weights:", {CLASSES[i]: round(w, 2) for i, w in class_weight.items()})

    model = build_model()
    RESULTS.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            RESULTS / "best_model.keras", monitor="val_accuracy",
            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True),
    ]
    history = model.fit(
        make_ds(train_p, train_y, training=True),
        validation_data=make_ds(val_p, val_y, training=False),
        epochs=args.epochs, class_weight=class_weight, callbacks=callbacks,
    )
    pd.DataFrame(history.history).to_csv(RESULTS / "history.csv", index=False)
    print(f"training took {(time.time() - t0) / 60:.1f} minutes")
    print("best model saved to results/best_model.keras")
    print("now run: python -m src.evaluate")


if __name__ == "__main__":
    main()
