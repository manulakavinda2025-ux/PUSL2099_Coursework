
import numpy as np


class MLP:

    def __init__(self, input_size=300, hidden_size=128,
                 output_size=100):

        np.random.seed(42)

        # Initialize weights
        self.W1 = np.random.randn(
            input_size, hidden_size
        ) * np.sqrt(2 / input_size)

        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(
            hidden_size, output_size
        ) * np.sqrt(2 / hidden_size)

        self.b2 = np.zeros((1, output_size))

    # Forward propagation
    def forward(self, X):

        self.Z1 = X @ self.W1 + self.b1

        # ReLU activation
        self.A1 = np.maximum(0, self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2

        # Softmax activation
        exp_values = np.exp(
            self.Z2 - np.max(self.Z2, axis=1, keepdims=True)
        )

        self.A2 = exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

        return self.A2

    # Cross-entropy loss
    def loss(self, y):

        m = len(y)

        correct_probs = self.A2[np.arange(m), y]

        return -np.mean(np.log(correct_probs + 1e-12))

    # Backpropagation
    def backward(self, X, y):

        m = len(y)

        dZ2 = self.A2.copy()
        dZ2[np.arange(m), y] -= 1
        dZ2 /= m

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T

        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2
        }


# Test the MLP
if __name__ == "__main__":

    data = np.load("mlp_training_data.npz")

    X = data["X"][:32]
    y = data["y"][:32]

    model = MLP()

    predictions = model.forward(X)

    current_loss = model.loss(y)

    gradients = model.backward(X, y)

    print("MLP MODEL TEST")
    print("--------------")
    print("Input shape:", X.shape)
    print("Prediction shape:", predictions.shape)
    print("Loss:", round(current_loss, 4))
    print("Gradient calculation: Successful")
    print("MLP MODEL COMPLETED!")
