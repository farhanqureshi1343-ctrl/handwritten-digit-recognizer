"""Model evaluation, per-class accuracy, and confusion-matrix error analysis.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 5 (Lab5_A85205223012.ipynb): `evaluate()` using `model.eval()` and
  `torch.no_grad()` to compute average loss and accuracy without gradient tracking.
- Lab 8 (Lab8_A85205223012.ipynb): `get_predictions()` using `torch.softmax()`
  for class probabilities, per-class accuracy breakdown, confusion matrix
  heatmap, and identifying the top confused digit pairs.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for CLI tests & web server
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import NUM_CLASSES


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute average loss and percentage accuracy (0-100) on a DataLoader.

    Mirrors `evaluate()` from Lab 5 and Lab 6.
    """
    # Turn off Dropout/BatchNorm training behavior and skip gradient tracking.
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            preds = logits.argmax(dim=1)

            # Accumulate total loss and correct guesses across all batches.
            batch_len = len(labels)
            total_loss += loss.item() * batch_len
            total_correct += (preds == labels).sum().item()
            total_samples += batch_len

    avg_loss = total_loss / total_samples
    accuracy_pct = 100.0 * total_correct / total_samples
    return avg_loss, accuracy_pct


def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect ground-truth labels, predicted labels, and softmax probabilities.

    Directly follows `get_predictions()` from Lab 8 (Lab8_A85205223012.ipynb).
    """
    # Run the model on all batches and convert raw scores into probabilities (0..1).
    model.eval()
    all_labels: List[torch.Tensor] = []
    all_preds: List[torch.Tensor] = []
    all_probs: List[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)  # Lab 8: logits -> probabilities
            all_probs.append(probs.cpu())
            all_preds.append(probs.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())

    # Join all batch results into single NumPy arrays for analysis.
    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    y_prob = torch.cat(all_probs).numpy()
    return y_true, y_pred, y_prob


def compute_per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> List[Dict[str, float]]:
    """Compute accuracy for each digit class 0..9 (Lab 8 Section 6.2)."""
    # Filter predictions one digit at a time (0..9) to check class-by-class accuracy.
    rows: List[Dict[str, float]] = []
    for cls in range(num_classes):
        mask = y_true == cls
        total = int(mask.sum())
        correct = int((y_pred[mask] == cls).sum()) if total > 0 else 0
        acc = (100.0 * correct / total) if total > 0 else 0.0
        rows.append(
            {
                "digit": cls,
                "correct": correct,
                "total": total,
                "accuracy_pct": round(acc, 2),
            }
        )
    return rows


def compute_confusion_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
    top_k: int = 5,
) -> Tuple[np.ndarray, List[Dict[str, int]]]:
    """Build the 10x10 confusion matrix and rank the most frequent mistakes.

    Follows Lab 8 Section 7.1 and 7.2.
    """
    # Build the 10x10 error grid and sort off-diagonal mistakes from largest to smallest.
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    pairs: List[Tuple[int, int, int]] = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs.sort(reverse=True)

    top_mistakes = [
        {"count": count, "true_digit": true_d, "predicted_digit": pred_d}
        for count, true_d, pred_d in pairs[:top_k]
    ]
    return cm, top_mistakes


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    """Save an annotated 10x10 confusion matrix heatmap (Lab 8 Section 7.1)."""
    # Draw the blue heatmap and write exact mistake/correct counts inside every cell.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_classes = cm.shape[0]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = list(range(num_classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(d) for d in ticks])
    ax.set_yticklabels([str(d) for d in ticks])
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    ax.set_title("MNIST Test Confusion Matrix (Best MLP)")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_per_class_accuracy_plot(
    per_class_rows: List[Dict[str, float]],
    overall_acc_pct: float,
    out_path: Path,
) -> None:
    """Save a bar chart of per-digit test accuracy with overall mean line (Lab 8 Section 6.3)."""
    # Plot one bar per digit (0..9) plus a dashed red line showing overall accuracy.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    digits = [str(r["digit"]) for r in per_class_rows]
    accs = [r["accuracy_pct"] for r in per_class_rows]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(digits, accs, color="#2563eb", alpha=0.85)
    ax.axhline(
        overall_acc_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall = {overall_acc_pct:.2f}%",
    )
    ax.set_ylim(max(0.0, min(accs) - 5.0), 100.5)
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Per-Class Test Accuracy on MNIST")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.15,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
