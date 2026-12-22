"""Rebuild mnist_dataset.csv from the official MNIST IDX files (optional)."""
import gzip
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

folder = sys.argv[1]
with gzip.open(f"{folder}/train-images-idx3-ubyte.gz") as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
with gzip.open(f"{folder}/train-labels-idx1-ubyte.gz") as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8)

# Class-balanced (stratified) 12,000-image sample keeps the CSV under GitHub's 25 MB web-upload limit
images, _, labels, _ = train_test_split(images, labels, train_size=12000, stratify=labels, random_state=42)
table = pd.DataFrame(images, columns=[f"pixel{i}" for i in range(784)])
table.insert(0, "label", labels)
table.to_csv("mnist_dataset.csv", index=False)
