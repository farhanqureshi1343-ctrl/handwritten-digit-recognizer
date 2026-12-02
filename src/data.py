"""MNIST dataset loading and user-canvas preprocessing into MNIST format.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 5 (Lab5_A85205223012.ipynb): Loading `datasets.MNIST`, scaling uint8 pixel
  values from `0..255` to `0.0..1.0`, splitting the 60,000 training images into
  50,000 train + 10,000 validation plus 10,000 test, and wrapping in
  `TensorDataset` + `DataLoader`.
- Lab 9 (Lab9_A85205223012.ipynb): Image transform/preprocessing concepts so
  real user-drawn inputs match the distribution the model was trained on.
"""

from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from src.config import BATCH_SIZE, DATA_DIR


def make_loader(
    features: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
) -> DataLoader:
    """Wrap feature and label tensors in a PyTorch DataLoader (Lab 5 & Lab 6)."""
    # Pair images with labels and feed them in small batches during training/testing.
    dataset = TensorDataset(features, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def load_mnist_loaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    val_size: int = 10_000,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Download/load MNIST and return `(train_loader, val_loader, test_loader)`.

    Exact Lab 5 pipeline:
    - Scale pixel values from `0..255` to `0.0..1.0`
    - Split 60,000 train examples into 50,000 train + 10,000 validation
    - Keep official 10,000 test examples untouched for final reporting
    """
    # Create data folder and download MNIST train (60k) and test (10k) sets.
    data_dir.mkdir(parents=True, exist_ok=True)
    train_set = datasets.MNIST(root=str(data_dir), train=True, download=True)
    test_set = datasets.MNIST(root=str(data_dir), train=False, download=True)

    # Lab 5 Section 2.1: normalize pixel range 0-255 -> 0.0-1.0
    x_all = train_set.data.float() / 255.0
    y_all = train_set.targets

    x_test = test_set.data.float() / 255.0
    y_test = test_set.targets

    # Split 60k training data into 50k train (study) and 10k validation (quiz).
    split_idx = len(x_all) - val_size
    x_train, y_train = x_all[:split_idx], y_all[:split_idx]
    x_val, y_val = x_all[split_idx:], y_all[split_idx:]

    # Shuffle only training batches; keep val and test order fixed.
    train_loader = make_loader(x_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(x_test, y_test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def preprocess_drawn_image(image: Image.Image) -> Tuple[torch.Tensor, np.ndarray, bool]:
    """Convert a user-drawn PIL image into a centered 28x28 MNIST-style tensor.

    Why this matters (connecting Lab 5 & Lab 9):
    MNIST digits are white strokes (`1.0`) on a black background (`0.0`), tightly
    fitted into a 20x20 box and centered by center-of-mass inside a 28x28 frame.
    Because MLPs are not translation-invariant (unlike CNNs in Lab 7/8), centering
    a user's off-center canvas stroke dramatically improves live accuracy.

    Returns:
        tensor: Float tensor of shape `(1, 28, 28)` in `[0.0, 1.0]`.
        preview_uint8: `(28, 28)` uint8 array (`0..255`) for UI visualization.
        is_blank: True if the canvas contains no visible strokes.
    """
    # Convert canvas image to single-channel grayscale array.
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # If the user drew dark strokes on a light background, invert to white-on-black
    if arr.mean() > 127.0:
        arr = 255.0 - arr

    # Threshold minor anti-aliasing noise before finding the digit bounding box
    mask = arr > 20.0
    if not np.any(mask):
        # Return early with is_blank=True if nothing was drawn on the pad.
        blank = np.zeros((28, 28), dtype=np.uint8)
        return torch.zeros((1, 28, 28), dtype=torch.float32), blank, True

    # Crop away empty black borders around the drawn stroke.
    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    cropped = arr[y_min:y_max, x_min:x_max]

    # Aspect-preserving resize so the longest side becomes 20 pixels (MNIST standard)
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized_pil = Image.fromarray(cropped.astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    resized = np.asarray(resized_pil, dtype=np.float32)

    # Place inside a 28x28 canvas, then shift so center of mass sits at (14, 14)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    # Compute ink center of mass and nudge the digit to the middle (13.5, 13.5).
    total_mass = canvas.sum()
    if total_mass > 0:
        grid_y, grid_x = np.indices((28, 28))
        cy = float((grid_y * canvas).sum() / total_mass)
        cx = float((grid_x * canvas).sum() / total_mass)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        canvas = _shift_image(canvas, shift_y, shift_x)

    # Normalize to [0.0, 1.0] (matching Lab 5 scaling)
    max_val = float(canvas.max())
    if max_val > 0:
        canvas = canvas / max_val

    # Build a 0-255 preview image for the UI and a (1, 28, 28) PyTorch tensor.
    preview_uint8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    tensor = torch.from_numpy(canvas).unsqueeze(0).float()  # Lab 4: unsqueeze(0) -> (1, 28, 28)
    return tensor, preview_uint8, False


def _shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2D array by `(dy, dx)` with zero-padding (no wrap-around)."""
    # Copy only overlapping source/destination slices so shifted pixels stay black at edges.
    h, w = img.shape
    shifted = np.zeros_like(img)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)

    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return shifted
