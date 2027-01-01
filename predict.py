"""Recognise one handwritten letter in an image (dark-on-light or light-on-dark).

Usage: python predict.py path/to/letter.png
"""
import sys

import numpy as np
import tensorflow as tf
from PIL import Image


def prepare(path):
    img = np.asarray(Image.open(path).convert("L"), dtype="float32")
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    if np.median(border) > 127:  # dark ink on light paper: invert like EMNIST
        img = 255 - img
    img = np.clip(img - np.median(border if np.median(border) <= 127 else 255 - border), 0, None)
    img = img / max(img.max(), 1) * 255
    ys, xs = np.where(img > 60)
    if len(ys) == 0:
        sys.exit("No letter found in the image.")
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # Scale the letter to fit 24x24 and centre it on a 28x28 canvas.
    scale = 24 / max(img.shape)
    size = (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale)))
    small = np.asarray(Image.fromarray(img.astype("uint8")).resize(size, Image.LANCZOS))
    canvas = np.zeros((28, 28), "float32")
    top, left = (28 - small.shape[0]) // 2, (28 - small.shape[1]) // 2
    canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
    return canvas[None, ..., None]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = tf.keras.models.load_model("models/letters_cnn.keras")
    proba = model.predict(prepare(sys.argv[1]), verbose=0)[0]
    for i in proba.argsort()[::-1][:3]:
        print(f"{chr(65 + i)}: {proba[i]:.1%}")
