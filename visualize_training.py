"""Animate the CNN learning: its guesses for 12 test letters during the first two epochs.

Trains the network of train.py again and records it (about 6 minutes on a 2-core CPU).
Writes results/training.gif
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split

from data import load
from train import BATCH, EPOCHS, LETTERS, build_model

GREEN, ORANGE, BLUE, GREY = "#15803d", "#c2410c", "#1d4ed8", "#4b5563"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def to_image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def save_gif(frames, path, ms=450, last_ms=3500):
    # One shared palette, built from a middle and the last frame, keeps colours stable.
    w, h = frames[-1].size
    both = Image.new("RGB", (w, 2 * h))
    both.paste(frames[len(frames) // 2], (0, 0))
    both.paste(frames[-1], (0, h))
    palette = both.quantize(200)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[ms] * (len(frames) - 1) + [last_ms])

RECORD = Path("data/training_record.npz")
STEPS = [0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 275, 350, 438, 550, 700, 877]


def record():
    X, y = load("train")
    X_te, y_te = load("test")
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
    rng = np.random.default_rng(3)
    pick = [rng.choice(np.where(y_te == LETTERS.index(c))[0]) for c in "ABEGHKMQRSWZ"]
    val = rng.choice(len(X_va), 1500, replace=False)
    model, probs, acc = build_model(), [], []

    def snapshot():
        probs.append(model(X_te[pick], training=False).numpy())
        acc.append(float((model.predict(X_va[val], batch_size=500, verbose=0).argmax(1) == y_va[val]).mean()))

    class Recorder(tf.keras.callbacks.Callback):
        step = 0

        def on_train_batch_end(self, batch, logs=None):
            self.step += 1
            if self.step in STEPS:
                snapshot()

    snapshot()
    per_epoch = int(np.ceil(len(X_tr) / BATCH))
    schedule = tf.keras.optimizers.schedules.CosineDecay(2e-3, EPOCHS * per_epoch)
    model.compile(tf.keras.optimizers.Adam(schedule), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=2, batch_size=BATCH, verbose=0, callbacks=[Recorder()])
    np.savez(RECORD, probs=probs, acc=acc, img=X_te[pick][..., 0], true=y_te[pick])


def main():
    if not RECORD.exists():
        record()
    d = np.load(RECORD)
    frames = []
    for k, step in enumerate(STEPS):
        fig = plt.figure(figsize=(10.4, 5.85), dpi=95)
        fig.text(0.04, 0.925, f"CNN: {step} training steps", fontsize=18, weight="bold")
        fig.text(0.04, 0.88, "Each step is a batch of 256 images", color=GREY)
        for i, img in enumerate(d["img"]):
            row, col = divmod(i, 4)
            ax = fig.add_axes([0.04 + col * 0.125, 0.61 - row * 0.275, 0.1, 0.19])
            ax.imshow(img, cmap="gray"); ax.axis("off")
            p = d["probs"][k][i]
            ax.set_title(f"{LETTERS[p.argmax()]}  {p.max():.0%}", fontsize=13, weight="bold", pad=4,
                         color=GREEN if p.argmax() == d["true"][i] else ORANGE)
        ax = fig.add_axes([0.63, 0.2, 0.33, 0.55])
        ax.plot(STEPS[:k + 1], d["acc"][:k + 1] * 100, color=BLUE, marker="o", ms=4, lw=2)
        ax.set(xlim=(-15, 920), ylim=(0, 100), xlabel="Training step", ylabel="Accuracy, %")
        ax.set_title(f"Validation accuracy: {d['acc'][k]:.0%}", loc="left")
        ax.grid(alpha=0.25)
        fig.text(0.63, 0.05, "Green: correct guess   Orange: wrong", color=GREY, fontsize=10)
        frames.append(to_image(fig))
    save_gif(frames, "results/training.gif", ms=1100)


if __name__ == "__main__":
    main()
