"""Download and load EMNIST Letters (26 classes, 28x28 grayscale)."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/akshaybahadur21/Alphabet-Recognition-EMNIST/master/gzip/"
DATA = Path("data")


def _read(split, kind):
    name = f"emnist-letters-{split}-{kind}-ubyte.gz"
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print("Downloading", name)
        urllib.request.urlretrieve(URL + name, path)
    return gzip.decompress(path.read_bytes())


def load(split):
    images = np.frombuffer(_read(split, "images-idx3"), np.uint8, offset=16).reshape(-1, 28, 28)
    labels = np.frombuffer(_read(split, "labels-idx1"), np.uint8, offset=8)
    # EMNIST stores images transposed; labels run 1..26.
    return images.transpose(0, 2, 1)[..., None], labels.astype("int64") - 1
