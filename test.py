import numpy as np
import matplotlib.pyplot as plt

from utils.data_loader import load_mnist_local
from partD_mlp.mlp import MLP


# =====================
# LOAD DATA
# =====================
X_train, y_train, X_test, y_test = load_mnist_local()

# Use smaller subset for quick testing
X_test_small = X_test[:1000]
y_test_small = y_test[:1000]

# One-hot encoding
y_test_onehot = np.zeros((len(y_test_small), 10))
y_test_onehot[np.arange(len(y_test_small)), y_test_small] = 1


# =====================
# LOAD TRAINED MODEL
# =====================
mlp = MLP(input_size=784)

mlp.W1 = np.load("W1.npy")
mlp.W2 = np.load("W2.npy")
mlp.W3 = np.load("W3.npy")

mlp.b1 = np.load("b1.npy")
mlp.b2 = np.load("b2.npy")
mlp.b3 = np.load("b3.npy")

print("✅ Model loaded successfully!")


# =====================
# TEST ACCURACY
# =====================
acc = mlp.accuracy(X_test_small, y_test_onehot)
print("Test Accuracy:", acc)


# =====================
# SHOW SOME PREDICTIONS
# =====================
print("\n--- Sample Predictions ---")

for i in range(5):
    sample = X_test_small[i].reshape(1, -1)

    pred = mlp.forward(sample)
    pred_label = np.argmax(pred)

    plt.imshow(X_test_small[i].reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {pred_label}, Actual: {y_test_small[i]}")
    plt.show()


# =====================
# RANDOM TESTING
# =====================
print("\n--- Random Samples ---")

for _ in range(5):
    idx = np.random.randint(0, len(X_test_small))

    sample = X_test_small[idx].reshape(1, -1)
    pred = mlp.forward(sample)
    pred_label = np.argmax(pred)

    plt.imshow(X_test_small[idx].reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {pred_label}, Actual: {y_test_small[idx]}")
    plt.show()


# =====================
# WRONG PREDICTIONS
# =====================
print("\n--- Wrong Predictions ---")

count = 0

for i in range(len(X_test_small)):
    sample = X_test_small[i].reshape(1, -1)

    pred = mlp.forward(sample)
    pred_label = np.argmax(pred)

    if pred_label != y_test_small[i]:
        plt.imshow(X_test_small[i].reshape(28, 28), cmap='gray')
        plt.title(f"Wrong → Pred: {pred_label}, Actual: {y_test_small[i]}")
        plt.show()

        count += 1
        if count == 5:
            break