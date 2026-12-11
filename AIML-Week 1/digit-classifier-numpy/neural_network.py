"""A minimal 2-layer Neural Network built from scratch using NumPy."""

import numpy as np


class SimpleNeuralNetwork:
    """Two-layer neural network (Input -> ReLU Hidden -> Softmax Output)."""

    def __init__(self, input_size=784, hidden_size=128, output_size=10, learning_rate=0.1, seed=42):
        rng = np.random.default_rng(seed)
        self.lr = learning_rate

        # Initialize weights (He init for ReLU, small normal init for Softmax output)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_size), size=(input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_size), size=(hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

        # Cache intermediate values during forward pass for backpropagation
        self.cache = {}

    @staticmethod
    def relu(z):
        """ReLU activation function: max(0, z)."""
        return np.maximum(0.0, z)

    @staticmethod
    def relu_derivative(z):
        """Derivative of ReLU with respect to z."""
        return (z > 0).astype(np.float32)

    @staticmethod
    def softmax(z):
        """Numerically stable Softmax activation for multi-class probabilities."""
        shifted = z - np.max(z, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def forward(self, X):
        """Run forward propagation and return predicted class probabilities."""
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)

        Z2 = A1 @ self.W2 + self.b2
        A2 = self.softmax(Z2)

        self.cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
        return A2

    @staticmethod
    def compute_loss(y_true_oh, y_pred):
        """Calculate mean categorical cross-entropy loss."""
        eps = 1e-12
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        sample_losses = -np.sum(y_true_oh * np.log(y_pred_clipped), axis=1)
        return float(np.mean(sample_losses))

    @staticmethod
    def compute_accuracy(y_true_labels, y_pred_probs):
        """Calculate classification accuracy from predicted probabilities."""
        preds = np.argmax(y_pred_probs, axis=1)
        return float(np.mean(preds == y_true_labels))

    def backward(self, X, y_true_oh):
        """Compute gradients via backpropagation and update weights with gradient descent."""
        m = X.shape[0]
        Z1 = self.cache["Z1"]
        A1 = self.cache["A1"]
        A2 = self.cache["A2"]

        # Output layer gradient (Softmax + Cross-Entropy simplifies to A2 - y_true)
        dZ2 = (A2 - y_true_oh) / m
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Hidden layer gradient
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent parameter update
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def predict(self, X):
        """Predict digit class labels (0-9) for input samples."""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)
