"""Train the NumPy neural network on MNIST digits and visualize results."""

import os
import numpy as np
import matplotlib.pyplot as plt

from data_loader import load_mnist
from neural_network import SimpleNeuralNetwork


def train_model(model, x_train, y_train_oh, y_train, x_test, y_test_oh, y_test,
                epochs=15, batch_size=64, seed=42):
    """Train the model using mini-batch gradient descent and record metrics."""
    rng = np.random.default_rng(seed)
    num_samples = x_train.shape[0]
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        # Shuffle training data each epoch
        indices = rng.permutation(num_samples)
        x_shuffled = x_train[indices]
        y_shuffled_oh = y_train_oh[indices]

        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            x_batch = x_shuffled[start:end]
            y_batch_oh = y_shuffled_oh[start:end]

            model.forward(x_batch)
            model.backward(x_batch, y_batch_oh)

        # Evaluate on full train and test sets after each epoch
        train_probs = model.forward(x_train)
        test_probs = model.forward(x_test)

        train_loss = model.compute_loss(y_train_oh, train_probs)
        test_loss = model.compute_loss(y_test_oh, test_probs)
        train_acc = model.compute_accuracy(y_train, train_probs)
        test_acc = model.compute_accuracy(y_test, test_probs)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Acc: {test_acc * 100:.2f}%"
        )

    return history


def plot_training_curves(history, output_dir="results"):
    """Plot training and test loss/accuracy across epochs."""
    os.makedirs(output_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=4)
    ax1.plot(epochs, history["test_loss"], label="Test Loss", marker="s", markersize=4)
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc", marker="o", markersize=4)
    ax2.plot(epochs, [a * 100 for a in history["test_acc"]], label="Test Acc", marker="s", markersize=4)
    ax2.set_title("Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved training curves to {save_path}")
    plt.show()


def plot_sample_predictions(model, x_test, y_test, output_dir="results", num_samples=10, seed=42):
    """Display a grid of sample test digits with predicted vs true labels."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(x_test), size=num_samples, replace=False)

    preds = model.predict(x_test[sample_indices])

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for ax, idx, pred in zip(axes.flat, sample_indices, preds):
        image = x_test[idx].reshape(28, 28)
        true_label = y_test[idx]
        color = "green" if pred == true_label else "red"

        ax.imshow(image, cmap="gray")
        ax.set_title(f"Pred: {pred} (True: {true_label})", color=color, fontsize=10)
        ax.axis("off")

    plt.suptitle("Sample Test Digit Predictions", fontsize=13)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "sample_predictions.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved sample predictions to {save_path}")
    plt.show()


def main():
    # Ensure relative paths work regardless of current working directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    print("Loading MNIST dataset...")
    (x_train, y_train_oh, y_train), (x_test, y_test_oh, y_test) = load_mnist("data")
    print(f"Loaded {len(x_train)} training samples and {len(x_test)} test samples.\n")

    model = SimpleNeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10,
        learning_rate=0.1,
        seed=42,
    )

    print("Starting training...")
    history = train_model(
        model,
        x_train, y_train_oh, y_train,
        x_test, y_test_oh, y_test,
        epochs=15,
        batch_size=64,
        seed=42,
    )

    final_test_acc = history["test_acc"][-1] * 100
    print(f"\nFinal Test Accuracy: {final_test_acc:.2f}%")

    plot_training_curves(history, output_dir="results")
    plot_sample_predictions(model, x_test, y_test, output_dir="results")


if __name__ == "__main__":
    main()
