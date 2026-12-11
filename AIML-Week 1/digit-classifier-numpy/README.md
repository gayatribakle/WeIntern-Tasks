# Basic Neural Network from Scratch (NumPy)

A minimal 2-layer neural network built from scratch using **Python** and **NumPy** (no ML frameworks) to classify handwritten digits (0–9) from the MNIST dataset, with **Matplotlib** visualizations.

## What This Project Implements

- **Forward Propagation & Activations** (`neural_network.py`):
  - Hidden layer with **ReLU** activation (`784 -> 128`)
  - Output layer with numerically stable **Softmax** activation (`128 -> 10`)
- **Loss & Accuracy** (`neural_network.py`):
  - **Categorical Cross-Entropy** loss
  - Classification **accuracy**
- **Training** (`main.py` & `neural_network.py`):
  - Backpropagation and mini-batch gradient descent
- **Visualizations** (`main.py`):
  - Training vs. test **loss and accuracy curves** (`results/training_curves.png`)
  - **Sample digit predictions** grid (`results/sample_predictions.png`)

## Project Structure

```text
digit-classifier-numpy/
├── data_loader.py       # Downloads and preprocesses MNIST using urllib + NumPy
├── neural_network.py    # 2-layer NN (ReLU, Softmax, loss, accuracy, backprop)
├── main.py              # Training loop and Matplotlib visualizations
├── requirements.txt     # numpy, matplotlib
└── README.md
```

## Setup & Run

```bash
pip install -r requirements.txt
python main.py
```

On the first run, `data_loader.py` downloads `mnist.npz` into `data/` automatically.
