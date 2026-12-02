"""Configurable Multi-Layer Perceptron (MLP) and activation function registry.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 2 (LAB2_Ibrokhimkhuja_R_A85205223012.ipynb): Activation functions
  (Sigmoid, Tanh, ReLU) and why non-linearities are needed beyond a linear
  perceptron (XOR / non-linear decision boundaries).
- Lab 3 (Lab3_A85205223012.ipynb): Multi-Layer Perceptron structure where hidden
  layers transform inputs before classification, and why activation derivatives
  control gradient flow during backpropagation.
- Lab 5 (Lab5_A85205223012.ipynb): `nn.Flatten()` + `nn.Linear(784, hidden)` ->
  activation -> `nn.Linear(..., 10)` architecture for MNIST.
- Lab 6 (Lab6_A85205223012.ipynb): `build_model()` factory supporting configurable
  depth, width, `nn.BatchNorm1d`, `nn.Dropout`, and `count_parameters()`.
"""

from typing import Callable, Dict
import torch
import torch.nn as nn

from src.config import INPUT_SIZE, NUM_CLASSES

# Registry mapping activation names to zero-arg PyTorch module factories
# (avoids duplicated if/elif chains and ensures fresh module instances per layer).
ACTIVATIONS: Dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.01),
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}

# Human-readable labels for charts, tables, and the web UI dropdown.
ACTIVATION_LABELS: Dict[str, str] = {
    "relu": "ReLU",
    "leaky_relu": "LeakyReLU (0.01)",
    "tanh": "Tanh",
    "sigmoid": "Sigmoid",
}


class DigitMLP(nn.Module):
    """Multi-Layer Perceptron for 28x28 grayscale digit classification.

    Follows the modular sequential hidden-block pattern from Lab 6
    (`Linear -> [BatchNorm1d] -> Activation -> [Dropout]`) combined with
    the `nn.Flatten()` input stage from Lab 5.
    """

    def __init__(
        self,
        depth: int = 3,
        width: int = 256,
        activation: str = "relu",
        dropout: float = 0.2,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        # Check inputs early so invalid network settings fail with a clear message.
        key = activation.lower()
        if key not in ACTIVATIONS:
            supported = ", ".join(sorted(ACTIVATIONS))
            raise ValueError(f"Unsupported activation '{activation}'. Choose from: {supported}")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if width < 1:
            raise ValueError("width must be at least 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

        # Save settings on the object so checkpoints know how to rebuild this model.
        self.depth = depth
        self.width = width
        self.activation_name = key
        self.dropout = dropout
        self.use_bn = use_bn

        layers: list[nn.Module] = [nn.Flatten()]  # Lab 5: (B, 1, 28, 28) or (B, 28, 28) -> (B, 784)
        in_features = INPUT_SIZE

        # Lab 6: build configurable hidden blocks uniformly in a loop
        for _ in range(depth):
            layers.append(nn.Linear(in_features, width))
            if use_bn:
                # Lab 6: BatchNorm1d stabilizes layer inputs and speeds convergence
                layers.append(nn.BatchNorm1d(width))
            layers.append(ACTIVATIONS[key]())  # Lab 2: non-linear activation
            if dropout > 0.0:
                # Lab 6: Dropout prevents co-adaptation and reduces overfitting gap
                layers.append(nn.Dropout(dropout))
            in_features = width

        # Lab 5: raw logits for 10 digit classes (nn.CrossEntropyLoss applies LogSoftmax)
        layers.append(nn.Linear(in_features, NUM_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits of shape `(batch_size, 10)`."""
        # Pass the input batch straight through the sequential layer stack.
        return self.network(x)


def build_mlp_model(
    depth: int = 3,
    width: int = 256,
    activation: str = "relu",
    dropout: float = 0.2,
    use_bn: bool = True,
) -> DigitMLP:
    """Factory function mirroring `build_model()` from Lab 6."""
    # Helper wrapper that constructs a DigitMLP with the chosen hyperparameters.
    return DigitMLP(
        depth=depth,
        width=width,
        activation=activation,
        dropout=dropout,
        use_bn=use_bn,
    )


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count, mirroring `count_parameters()` in Lab 6."""
    # Add up the number of learnable weights and biases across all layers.
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
