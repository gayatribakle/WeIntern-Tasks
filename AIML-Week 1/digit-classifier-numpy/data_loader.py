"""Load and preprocess the MNIST digit dataset using only standard library + NumPy."""

import os
import urllib.request
import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def one_hot_encode(labels, num_classes=10):
    """Convert integer digit labels (0-9) into one-hot vectors."""
    return np.eye(num_classes)[labels]


def load_mnist(data_dir="data"):
    """Download (if needed), normalize, flatten, and return MNIST train/test splits."""
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, "mnist.npz")

    if not os.path.exists(file_path):
        print(f"Downloading MNIST dataset to {file_path}...")
        urllib.request.urlretrieve(MNIST_URL, file_path)
        print("Download complete.")

    with np.load(file_path) as data:
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]

    # Keep copies of original 28x28 images if needed for plotting, and flatten + normalize inputs
    x_train_flat = x_train.reshape(x_train.shape[0], -1).astype(np.float32) / 255.0
    x_test_flat = x_test.reshape(x_test.shape[0], -1).astype(np.float32) / 255.0

    y_train_oh = one_hot_encode(y_train, num_classes=10)
    y_test_oh = one_hot_encode(y_test, num_classes=10)

    return (x_train_flat, y_train_oh, y_train), (x_test_flat, y_test_oh, y_test)
