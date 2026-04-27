import numpy as np
import os

def load_mnist_local(path="data/mnist/"):

    def load_images(file):
        with open(file, 'rb') as f:
            f.read(16)  # skip header
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(-1, 784)

    def load_labels(file):
        with open(file, 'rb') as f:
            f.read(8)
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data
    
    X_train = load_images(os.path.join(path, "train-images.idx3-ubyte"))
    y_train = load_labels(os.path.join(path, "train-labels.idx1-ubyte"))

    X_test = load_images(os.path.join(path, "t10k-images.idx3-ubyte"))
    y_test = load_labels(os.path.join(path, "t10k-labels.idx1-ubyte"))

    

    return X_train, y_train, X_test, y_test


def load_mnist_binary_local():
    X, y, _, _ = load_mnist_local()

    # Filter 0 and 1 only
    mask = (y == 0) | (y == 1)
    X = X[mask]
    y = y[mask]

    y = np.where(y == 0, -1, 1)

    return X[:2000], y[:2000]