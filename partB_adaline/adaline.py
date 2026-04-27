import numpy as np
import matplotlib.pyplot as plt

class Adaline:
    def __init__(self, lr=0.00001, epochs=20):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        self.losses = []

        for epoch in range(self.epochs):

            # Linear output (NO activation here)
            output = np.dot(X, self.weights) + self.bias

            # Error
            errors = y - output

            # Update weights (Delta Rule)
            self.weights += self.lr * np.dot(X.T, errors) / len(X)
            self.bias += self.lr * np.mean(errors)

            # Mean Squared Error
            loss = (errors**2).mean() / 2
            self.losses.append(loss)

            print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

    def predict(self, X):
        output = np.dot(X, self.weights) + self.bias
        return np.where(output >= 0, 1, -1)
    
def compare_learning_rates(X,y):
        rates = [0.0001, 0.001, 0.01, 0.1]
        for lr in rates:
            
            model = Adaline(lr=lr, epochs=20)
            model.fit(X, y)
            plt.plot(model.losses, label=f"lr={lr}")
        
        plt.title("Learning Rate Comparison (Adaline)")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.legend()
        plt.show()


def plot_loss(losses):
    plt.plot(losses)
    plt.title("Adaline Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.show()