import numpy as np
def __init__(self, input_size=784, hidden1=128, hidden2=64, output=10, lr=0.001):

    self.lr = lr

    # ✅ Weights (He init)
    self.W1 = np.random.randn(input_size, hidden1) * 0.01
    self.W2 = np.random.randn(hidden1, hidden2) * 0.01
    self.W3 = np.random.randn(hidden2, output) * 0.01

    # ✅ ADD THESE (BIAS)
    self.b1 = np.zeros((1, hidden1))
    self.b2 = np.zeros((1, hidden2))
    self.b3 = np.zeros((1, output))