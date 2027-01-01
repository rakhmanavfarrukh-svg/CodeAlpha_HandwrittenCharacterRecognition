"""Train a CNN on EMNIST Letters."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

from data import load

LETTERS = [chr(65 + i) for i in range(26)]
EPOCHS, BATCH = 7, 256
tf.keras.utils.set_random_seed(42)


def build_model():
    def block(x, filters, drop):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        return layers.Dropout(drop)(layers.MaxPooling2D()(x))

    inputs = layers.Input((28, 28, 1))
    x = layers.Rescaling(1 / 255)(inputs)
    # Active only during training.
    x = layers.RandomRotation(0.03)(x)
    x = layers.RandomTranslation(0.08, 0.08)(x)
    x = block(x, 32, 0.2)
    x = block(x, 64, 0.3)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.4)(layers.Dense(192, activation="relu")(x))
    return tf.keras.Model(inputs, layers.Dense(26, activation="softmax")(x))


def main():
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    X, y = load("train")
    X_te, y_te = load("test")
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
    print(X_tr.shape, X_va.shape, X_te.shape)

    model = build_model()
    steps = EPOCHS * int(np.ceil(len(X_tr) / BATCH))
    model.compile(tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(2e-3, steps)),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=EPOCHS, batch_size=BATCH, verbose=2,
                     callbacks=[tf.keras.callbacks.ModelCheckpoint("models/letters_cnn.keras",
                                                                   monitor="val_accuracy", save_best_only=True)])
    model = tf.keras.models.load_model("models/letters_cnn.keras")
    proba = model.predict(X_te, batch_size=512, verbose=0)
    pred = proba.argmax(1)
    report = classification_report(y_te, pred, target_names=LETTERS, output_dict=True)
    pd.DataFrame(report).T.round(3).to_csv("results/classification_report.csv")
    top2 = float(np.mean([t in p for t, p in zip(y_te, np.argsort(proba, 1)[:, -2:])]))
    cm = confusion_matrix(y_te, pred)
    off = cm - np.diag(np.diag(cm))
    pairs = [(LETTERS[i], LETTERS[j], int(off[i, j])) for i, j in
             zip(*np.unravel_index(np.argsort(off, axis=None)[::-1][:6], off.shape))]
    summary = {"test_accuracy": float((pred == y_te).mean()), "test_top2_accuracy": top2,
               "macro_f1": report["macro avg"]["f1-score"], "test_images": len(y_te),
               "parameters": model.count_params(), "most_confused_true_pred_count": pairs}
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, m in zip(ax, ["accuracy", "loss"]):
        a.plot(range(1, EPOCHS + 1), hist.history[m], label="train")
        a.plot(range(1, EPOCHS + 1), hist.history["val_" + m], label="validation")
        a.set_title(m); a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig("results/training_curves.png", dpi=130)

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay(cm, display_labels=LETTERS).plot(ax=ax, cmap="Blues", colorbar=False,
                                                            text_kw={"fontsize": 7})
    fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=130)

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 8, figsize=(11, 4.8))
    Path("samples").mkdir(exist_ok=True)
    for a, i in zip(axes.ravel(), rng.choice(len(y_te), 24, replace=False)):
        a.imshow(X_te[i, ..., 0], cmap="gray"); a.axis("off")
        a.set_title(f"{LETTERS[y_te[i]]} -> {LETTERS[pred[i]]}", fontsize=10,
                    color="green" if pred[i] == y_te[i] else "red")
    fig.suptitle("True -> predicted"); fig.tight_layout(); fig.savefig("results/predictions.png", dpi=130)
    for i in rng.choice(len(y_te), 3, replace=False):
        plt.imsave(f"samples/{LETTERS[y_te[i]]}_{i}.png", X_te[i, ..., 0], cmap="gray")


if __name__ == "__main__":
    main()
