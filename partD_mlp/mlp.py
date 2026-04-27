import numpy as np

class MLP:
    def __init__(self, input_size=784, hidden1=128, hidden2=64, output=10, lr=0.05):

        self.lr = lr

        # Initialize weights
        self.W1 = np.random.randn(input_size, hidden1) * 0.01
        self.W2 = np.random.randn(hidden1, hidden2) * 0.01
        self.W3 = np.random.randn(hidden2, output) * 0.01
        #intialize bias 
        self.b1 = np.zeros((1, hidden1))
        self.b2 = np.zeros((1, hidden2))
        self.b3 = np.zeros((1, output))

    def relu(self, x):
        return np.where(x > 0, x, 0.01 * x)
    
    def relu_derivative(self, x):
        return np.where(x > 0, 1, 0.01)

    

    def softmax(self, x):
        exp = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)
        
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.relu(self.Z2)
        
        self.Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = self.softmax(self.Z3)

        return self.A3

    def backward(self, X, y, output):
        m = y.shape[0]
        
        dZ3 = output - y
        dW3 = self.A2.T @ dZ3 / m
        db3 = np.sum(dZ3, axis=0, keepdims=True) / m

    # Hidden layer 2
        dZ2 = (dZ3 @ self.W3.T) * self.relu_derivative(self.Z2)
        dW2 = self.A1.T @ dZ2 / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # Hidden layer 1
        dZ1 = (dZ2 @ self.W2.T) * self.relu_derivative(self.Z1)
        dW1 = X.T @ dZ1 / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    # Update weights + bias
        self.W3 -= self.lr * dW3
        self.W2 -= self.lr * dW2
        self.W1 -= self.lr * dW1

        self.b3 -= self.lr * db3
        self.b2 -= self.lr * db2
        self.b1 -= self.lr * db1

    def accuracy(self, X, y_true):
        pred = self.forward(X)
        pred_labels = np.argmax(pred, axis=1)
        true_labels = np.argmax(y_true, axis=1)
        return np.mean(pred_labels == true_labels)
        
    
    
    
    def train(self, X, y, epochs=20, batch_size=64):
        n = X.shape[0]
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        for epoch in range(epochs):
            

            for i in range(0, n, batch_size):
                indices = np.random.permutation(n)
                X = X[indices]
                y = y[indices]
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]

                output = self.forward(X_batch)
                self.backward(X_batch, y_batch, output)

        # Evaluate after epoch
            output_full = self.forward(X)
            loss = -np.mean(np.sum(y * np.log(output_full + 1e-8), axis=1))
            acc = self.accuracy(X, y)

            
            print(f"Epoch {epoch+1}, Loss: {loss:.4f}, Acc: {acc:.4f}")