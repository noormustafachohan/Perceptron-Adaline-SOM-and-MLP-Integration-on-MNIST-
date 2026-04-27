import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    def __init__(self, lr=0.01, epochs=20):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        """
        Train Perceptron using update rule:
        w(t+1) = w(t) + η * (d - y) * x
        """

        n_samples, n_features = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0

        self.errors_per_epoch = []

        for epoch in range(self.epochs):
            errors = 0

            for xi, target in zip(X, y):
                indices = np.random.permutation(len(X))
                X = X[indices]
                y = y[indices]

                # Prediction
                linear_output = np.dot(xi, self.weights) + self.bias
                y_pred = self.activation(linear_output)

                # Update rule
                update = self.lr * (target - y_pred)

                self.weights += update * xi
                self.bias += update

                # Count misclassifications
                if update != 0:
                    errors += 1

            self.errors_per_epoch.append(errors)
            print(f"Epoch {epoch+1}, Errors: {errors}")

    def activation(self, x):
        """
        Step activation function
        """
        return np.where(x >= 0, 1, -1)

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return self.activation(linear_output)
    
def plot_errors(errors):
        import matplotlib.pyplot as plt
        plt.plot(range(1, len(errors)+1), errors, marker='o')
        plt.xlabel("Epochs")
        plt.ylabel("Misclassifications")
        plt.title("Perceptron Convergence")
        plt.show()