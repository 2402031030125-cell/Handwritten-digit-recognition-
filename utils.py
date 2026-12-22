"""Data loading and image preprocessing shared by training and the app."""
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
from sklearn.model_selection import train_test_split

SEED = 42


def load_splits(path="mnist_dataset.csv"):
    """Return (train, validation, test) pairs using a fixed 80/10/10 stratified split."""
    data = pd.read_csv(path)
    y = data["label"].to_numpy()
    x = data.drop(columns="label").to_numpy(np.float32).reshape(-1, 28, 28, 1) / 255.0
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def preprocess(image):
    """Convert any picture of a single digit to the MNIST format: 28x28, white on black, centred.

    Returns None if no digit is found.
    """
    image = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    gray = np.array(Image.alpha_composite(white, image).convert("L"), dtype=np.float32)
    # MNIST digits are white on black, so invert pictures with a light background
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255 - gray
    gray = np.clip(gray - np.median(gray), 0, None)  # remove the background level
    if gray.max() < 30:
        return None
    gray *= 255 / gray.max()
    gray[gray < 50] = 0
    rows, cols = np.nonzero(gray)
    digit = Image.fromarray(gray[rows.min():rows.max() + 1, cols.min():cols.max() + 1].astype(np.uint8))
    scale = 20 / max(digit.size)
    size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    canvas = np.zeros((28, 28), np.float32)
    left, top = (28 - size[0]) // 2, (28 - size[1]) // 2
    canvas[top:top + size[1], left:left + size[0]] = np.array(digit.resize(size, Image.LANCZOS))
    cy, cx = ndimage.center_of_mass(canvas)  # MNIST centres digits by centre of mass
    canvas = ndimage.shift(canvas, (13.5 - cy, 13.5 - cx), order=1)
    return (canvas / 255.0).reshape(1, 28, 28, 1).astype(np.float32)
