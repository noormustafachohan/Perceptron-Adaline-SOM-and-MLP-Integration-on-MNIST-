from utils.data_loader import load_mnist_local, load_mnist_binary_local

from partA_perceptron.perceptron import Perceptron, plot_errors
from partB_adaline.adaline import Adaline, plot_loss, compare_learning_rates
from partC_som.som import SOM
from partD_mlp.mlp import MLP

import numpy as np
import matplotlib.pyplot as plt


# =====================
# LOAD DATA ONCE
# =====================

X_train, y_train, X_test, y_test = load_mnist_local()
X_train = (X_train / 255.0) - 0.5
X_test = (X_test / 255.0) - 0.5


# =====================
# PART A — PERCEPTRON
# =====================
print("\n--- Perceptron ---")

X_bin, y_bin = load_mnist_binary_local()

p = Perceptron()
p.fit(X_bin, y_bin)
plot_errors(p.errors_per_epoch)


# =====================
# PART B — ADALINE
# =====================
print("\n--- Adaline ---")

# Use smaller subset for speed
X_bin = X_train[:20000]
y_bin = y_train[:20000]

# Convert to binary (-1, 1)
y_bin = np.where(y_bin == 0, 1, -1)

# 🔥 Compare learning rates (for report)
compare_learning_rates(X_bin, y_bin)

# 🔥 Train final model
a = Adaline(lr=0.0001, epochs=50)
a.fit(X_bin, y_bin)
plot_loss(a.losses)


# =====================
# PART C — SOM
# =====================
print("\n--- SOM ---")

X_som = X_train[:2000]  # reduce size for speed

som = SOM()
som.train(X_som, epochs=2)

cluster = som.get_cluster(X_som[0])
print("Sample cluster:", cluster)

som.plot_u_matrix()


# =====================
# PART D — MLP
# =====================
print("\n--- MLP ---")

X = X_train[:20000]
y_full = y_train[:20000]

# One-hot encoding
y_onehot = np.zeros((len(y_full), 10))
y_onehot[np.arange(len(y_full)), y_full] = 1

# Add SOM feature
som_features = []

for x in X:
    cluster = som.get_cluster(x)
    som_features.append(cluster[0]*10 + cluster[1])

som_features = np.array(som_features).reshape(-1,1)

# Normalize
som_features = som_features / np.max(som_features)

# Combine features
X_augmented = X
mlp = MLP(input_size=784, lr=0.01)
print("X shape:", X_augmented.shape)
print("W1 shape:", mlp.W1.shape)
mlp.train(X, y_onehot, epochs=50)


# =====================
# TESTING (VERY IMPORTANT)
# =====================
print("\n--- TESTING ---")

X_test_small = X_test[:1000]
y_test_small = y_test[:1000]

# One-hot encode test labels
y_test_onehot = np.zeros((len(y_test_small), 10))
y_test_onehot[np.arange(len(y_test_small)), y_test_small] = 1

# ✅ NO SOM HERE
X_test_input = X_test_small

# Accuracy
acc = mlp.accuracy(X_test_input, y_test_onehot)
print("Test Accuracy:", acc)

# Show one sample
sample = X_test_small[0].reshape(1, -1)

# ✅ NO SOM HERE
pred = mlp.forward(sample)
pred_label = np.argmax(pred)

plt.imshow(X_test_small[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {pred_label}, Actual: {y_test_small[0]}")
plt.show()


# SAVE MODEL
np.save("W1.npy", mlp.W1)
np.save("W2.npy", mlp.W2)
np.save("W3.npy", mlp.W3)

np.save("b1.npy", mlp.b1)
np.save("b2.npy", mlp.b2)
np.save("b3.npy", mlp.b3)

print("Model saved successfully!")