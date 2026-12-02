"""Central configuration, reproducibility seeding, and device setup.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 4 (Lab4_A85205223012.ipynb): Reproducibility with `torch.manual_seed` and
  automatic device selection (`cuda` vs `cpu`).
- Lab 6 (Lab6_A85205223012.ipynb): Unified `set_seed` helper fixing Python,
  NumPy, and PyTorch random number generators, plus centralized hyperparameters.
"""

from pathlib import Path
import random
import numpy as np
import torch

# Find the project root folder automatically so paths work on any machine.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Shared dataset and seed settings used across all experiments.
DEFAULT_SEED = 42
BATCH_SIZE = 64  # Lab 5 & Lab 6: mini-batch size of 64
NUM_CLASSES = 10
INPUT_SIZE = 28 * 28  # Flattened 28x28 MNIST image -> 784 features (Lab 5)

# Fair baseline MLP architecture for activation function comparison (Lab 6 pattern)
DEFAULT_DEPTH = 3
DEFAULT_WIDTH = 256
DEFAULT_DROPOUT = 0.2
DEFAULT_USE_BN = True
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 10

# Order of activation functions tested in the benchmark.
ACTIVATION_ORDER = ("relu", "leaky_relu", "tanh", "sigmoid")


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for repeatable experiments.

    Directly follows `set_seed()` from Lab 6 (Lab6_A85205223012.ipynb) and
    reproducibility principles from Lab 4 (Lab4_A85205223012.ipynb).
    """
    # Lock random generators so every model starts with identical weights.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select GPU (`cuda`) if available, otherwise fall back to CPU.

    Follows device selection pattern from Lab 4 (Lab4_A85205223012.ipynb).
    """
    # Use an NVIDIA GPU when available for speed, otherwise run on CPU.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
