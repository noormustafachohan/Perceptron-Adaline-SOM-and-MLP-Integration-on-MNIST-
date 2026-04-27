import numpy as np
import matplotlib.pyplot as plt



print("SOM FILE LOADING...")

class SOM:
    def __init__(self, grid_size=(10,10), input_dim=784, lr=0.5, sigma=5):
        self.grid_size = grid_size
        self.lr = lr
        self.sigma = sigma

        # Initialize weights randomly
        self.weights = np.random.rand(grid_size[0], grid_size[1], input_dim)

    def find_bmu(self, x):
        """
        Best Matching Unit (BMU)
        """
        distances = np.linalg.norm(self.weights - x, axis=2)
        return np.unravel_index(np.argmin(distances), self.grid_size)

    def train(self, X, epochs=10):
       

        for epoch in range(epochs):

            for x in X:

                bmu = self.find_bmu(x)

                for i in range(self.grid_size[0]):
                    for j in range(self.grid_size[1]):

                        dist = np.linalg.norm(np.array([i,j]) - np.array(bmu))

                        # Gaussian neighborhood
                        h = np.exp(-(dist**2) / (2 * (self.sigma**2)))

                        # Update weights
                        self.weights[i,j] += self.lr * h * (x - self.weights[i,j])

            print(f"SOM Epoch {epoch+1}")

    def quantization_error(self, X):
        error = 0
        for x in X:
            bmu = self.find_bmu(x)
            w = self.weights[bmu]
            error += np.linalg.norm(x - w)
        return error / len(X)


    def topographic_error(self, X):
        error = 0
        for x in X:
            distances = np.linalg.norm(self.weights - x, axis=2)
            flat = distances.flatten()
            
            bmu1 = np.argmin(flat)
            flat[bmu1] = np.inf
            bmu2 = np.argmin(flat)
            
            bmu1_coords = np.unravel_index(bmu1, self.grid_size)
            bmu2_coords = np.unravel_index(bmu2, self.grid_size)
            if np.linalg.norm(np.array(bmu1_coords) - np.array(bmu2_coords)) > 1:
                error += 1
        return error / len(X)    
    
    def plot_u_matrix(self):
        umatrix = np.zeros(self.grid_size)
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                neighbors = []
                
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < self.grid_size[0] and 0 <= nj < self.grid_size[1]:
                            neighbors.append(self.weights[ni, nj])
                distances = [np.linalg.norm(self.weights[i,j] - n) for n in neighbors]
                umatrix[i,j] = np.mean(distances)

        plt.imshow(umatrix, cmap='viridis')
        plt.title("U-Matrix")
        plt.colorbar()
        plt.show()

    def get_cluster(self, x):
        return self.find_bmu(x)