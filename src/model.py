"""The model: frozen VGG19 + a small custom head.

Why VGG19: it is a plain stack of 3x3 convolutions, so it is easy to
explain in a viva, and its ImageNet features transfer well to X-rays.
The base stays frozen - with only a few thousand X-rays, unfreezing
143M parameters would overfit fast. Only the head below is trained.

Head: GlobalAveragePooling -> Dense(256, relu) -> BatchNorm -> Dropout(0.5)
      -> Dense(4, softmax)
BatchNorm steadies training on small batches; Dropout 0.5 stops the
head memorising the training set. Adamax (Adam with the infinity norm)
is steadier than Adam on the sparse gradients you get from X-rays.
"""
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, IMG_SIZE, LEARNING_RATE  # noqa: E402


def build_model():
    base = VGG19(
        weights="imagenet", include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False  # frozen: only the head learns

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adamax(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def preprocess(image, label):
    # VGG19 expects BGR with ImageNet mean subtracted; the Keras helper
    # does that. Images arrive as RGB uint8, so convert to float first.
    image = tf.cast(image, tf.float32)
    return preprocess_input(image), label


if __name__ == "__main__":
    model = build_model()
    model.summary()
