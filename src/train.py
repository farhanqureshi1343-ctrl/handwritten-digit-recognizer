"""Training loop, activation function comparison, and checkpointing.

Techniques referenced from IriXsi/LAB_works_AIML302:
- Lab 2 (LAB2_Ibrokhimkhuja_R_A85205223012.ipynb): Plotting and comparing
  activation functions (Sigmoid, Tanh, ReLU) and understanding their shapes.
- Lab 5 (Lab5_A85205223012.ipynb): The 5-step PyTorch training loop
  (`zero_grad`, forward, `CrossEntropyLoss`, `backward`, `step`), tracking
  `history` (`train_loss`, `train_acc`, `val_loss`, `val_acc`), finding
  `best_epoch`, and plotting comparison curves (`plot_history`, `plot_comparison`).
- Lab 6 (Lab6_A85205223012.ipynb): Best-validation-accuracy checkpointing
  (`torch.save(model.state_dict(), ...)`), reloading the best checkpoint with
  `load_state_dict`, parameter counting, and tabular model selection.
"""

import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    ACTIVATION_ORDER,
    ARTIFACTS_DIR,
    DEFAULT_DEPTH,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_USE_BN,
    DEFAULT_WIDTH,
    get_device,
    set_seed,
)
from src.data import load_mnist_loaders
from src.evaluate import (
    compute_confusion_analysis,
    compute_per_class_accuracy,
    evaluate_model,
    get_predictions,
    save_confusion_matrix_plot,
    save_per_class_accuracy_plot,
)
from src.models import ACTIVATION_LABELS, build_mlp_model, count_parameters


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Run one full pass over the training DataLoader (Lab 5 & Lab 6 5-step loop)."""
    model.train()  # Enables Dropout & BatchNorm training statistics (Lab 6)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Track total loss and right guesses across every batch in this epoch.
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()          # 1. Clear gradients from previous batch
        logits = model(images)         # 2. Forward pass -> raw logits
        loss = loss_fn(logits, labels) # 3. Compute CrossEntropyLoss (Lab 5)
        loss.backward()                # 4. Backpropagate gradients (Lab 3 / Lab 4 autograd)
        optimizer.step()               # 5. Update weights

        # Add this batch's loss and correct-prediction count to the epoch totals.
        batch_len = len(labels)
        total_loss += loss.item() * batch_len
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_len

    return total_loss / total_samples, 100.0 * total_correct / total_samples


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train an MLP and save the best-validation-accuracy checkpoint (Lab 6)."""
    # Move model to CPU/GPU and set up CrossEntropyLoss + Adam optimizer.
    if device is None:
        device = get_device()
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()  # Lab 5 Section 3.1
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Lab 5 & Lab 6

    # Store per-epoch metrics so we can plot learning curves later.
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        # Train one full round, then grade the model on the unseen validation set.
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = evaluate_model(model, val_loader, loss_fn, device)

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 3))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 3))

        saved_note = ""
        if checkpoint_path is not None and val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            # Lab 6 Section 4.2: save state_dict only when validation improves
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "depth": model.depth,
                        "width": model.width,
                        "activation": model.activation_name,
                        "dropout": model.dropout,
                        "use_bn": model.use_bn,
                    },
                    "best_val_acc": best_val_acc,
                },
                checkpoint_path,
            )
            saved_note = " <- saved best"

        if verbose:
            print(
                f"  Epoch {epoch:2d}/{epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:5.2f}% | "
                f"val loss {val_loss:.4f} acc {val_acc:5.2f}%{saved_note}"
            )

    return history


def save_activation_reference_plot(out_path: Path) -> None:
    """Plot Sigmoid, Tanh, ReLU, and LeakyReLU curves (Lab 2 Section 3)."""
    # Compute all 4 activation curves over [-5, 5] and save them side by side.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    z = np.linspace(-5.0, 5.0, 300)
    curves = [
        ("ReLU", np.maximum(0.0, z)),
        ("LeakyReLU (0.01)", np.where(z >= 0.0, z, 0.01 * z)),
        ("Tanh", np.tanh(z)),
        ("Sigmoid", 1.0 / (1.0 + np.exp(-z))),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, (title, vals) in zip(axes, curves):
        ax.plot(z, vals, color="#1d4ed8", linewidth=2)
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.axvline(0, color="grey", linewidth=0.7)
        ax.set_title(title)
        ax.set_xlabel("z")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("activation(z)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_comparison_plot(histories: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    """Plot validation loss and validation accuracy side-by-side (Lab 5 `plot_comparison`)."""
    # Draw validation loss (left) and accuracy (right) for every tested activation.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, hist in histories.items():
        epochs = range(1, len(hist["val_loss"]) + 1)
        axes[0].plot(epochs, hist["val_loss"], marker="o", linewidth=2, label=name)
        axes[1].plot(epochs, hist["val_acc"], marker="o", linewidth=2, label=name)

    axes[0].set_title("Activation Comparison - Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Activation Comparison - Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_best_model_curves(history: Dict[str, List[float]], title: str, out_path: Path) -> None:
    """Plot train vs val loss and accuracy for the winning model (Lab 5 `plot_history`)."""
    # Compare train vs validation curves to verify the winning model is not overfitting.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train")
    axes[1].plot(epochs, history["val_acc"], marker="o", label="Validation")
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_activation_experiment(
    epochs: int = DEFAULT_EPOCHS,
    depth: int = DEFAULT_DEPTH,
    width: int = DEFAULT_WIDTH,
    dropout: float = DEFAULT_DROPOUT,
    use_bn: bool = DEFAULT_USE_BN,
    lr: float = DEFAULT_LR,
    activations: Sequence[str] = ACTIVATION_ORDER,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Dict:
    """Train and compare MLPs across activation functions, then evaluate the winner.

    Combines:
    - Lab 2 activation comparison (ReLU, LeakyReLU, Tanh, Sigmoid)
    - Lab 5 MNIST train/val/test split & learning-curve diagnostics
    - Lab 6 checkpointing & best-model selection
    - Lab 8 per-class accuracy & confusion matrix error analysis
    """
    # Prepare output folder, device, and MNIST train/val/test data loaders.
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Running experiment on device: {device}")

    train_loader, val_loader, test_loader = load_mnist_loaders()
    loss_fn = nn.CrossEntropyLoss()

    histories: Dict[str, Dict[str, List[float]]] = {}
    results: List[Dict] = []

    # Train one identical-architecture MLP for each activation function.
    for act in activations:
        label = ACTIVATION_LABELS.get(act, act)
        print(f"\n=== Training MLP with {label} ===")
        set_seed(DEFAULT_SEED)  # Lab 6: identical weight initialization per activation
        model = build_mlp_model(
            depth=depth,
            width=width,
            activation=act,
            dropout=dropout,
            use_bn=use_bn,
        )
        ckpt_path = artifacts_dir / f"mlp_{act}.pt"

        # Time the training run and save the best validation checkpoint.
        t0 = time.perf_counter()
        hist = train_model(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=lr,
            device=device,
            checkpoint_path=ckpt_path,
            verbose=True,
        )
        elapsed = time.perf_counter() - t0

        # Lab 6 Section 11: reload best checkpoint before test evaluation
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        test_loss, test_acc = evaluate_model(model, test_loader, loss_fn, device)

        # Record summary stats (best epoch, test score, and train-val gap).
        best_val_acc = max(hist["val_acc"])
        best_epoch = hist["val_acc"].index(best_val_acc) + 1
        lowest_val_loss = min(hist["val_loss"])
        overfit_gap = round(hist["train_acc"][-1] - hist["val_acc"][-1], 2)

        histories[label] = hist
        results.append(
            {
                "activation": act,
                "label": label,
                "parameters": count_parameters(model),
                "best_epoch": best_epoch,
                "best_val_acc": round(best_val_acc, 2),
                "lowest_val_loss": round(lowest_val_loss, 4),
                "final_train_acc": round(hist["train_acc"][-1], 2),
                "overfit_gap_pct": overfit_gap,
                "test_acc": round(test_acc, 2),
                "test_loss": round(test_loss, 4),
                "train_seconds": round(elapsed, 2),
                "checkpoint": ckpt_path.name,
            }
        )

    # Sort descending by validation accuracy (Lab 6 model selection rule: select on val, report on test)
    results.sort(key=lambda r: r["best_val_acc"], reverse=True)
    best_entry = results[0]
    best_act = best_entry["activation"]
    best_ckpt_path = artifacts_dir / best_entry["checkpoint"]

    # Copy winning checkpoint to best_model.pt for easy deployment
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    torch.save(best_ckpt, artifacts_dir / "best_model.pt")

    # Lab 8 detailed error analysis on the best model
    best_model = build_mlp_model(
        depth=depth,
        width=width,
        activation=best_act,
        dropout=dropout,
        use_bn=use_bn,
    ).to(device)
    best_model.load_state_dict(best_ckpt["state_dict"])
    y_true, y_pred, _ = get_predictions(best_model, test_loader, device)
    per_class = compute_per_class_accuracy(y_true, y_pred)
    cm, top_mistakes = compute_confusion_analysis(y_true, y_pred, top_k=5)

    # Generate all visual artifacts (Labs 2, 5, 8)
    save_activation_reference_plot(artifacts_dir / "activation_functions_reference.png")
    save_comparison_plot(histories, artifacts_dir / "activation_comparison.png")
    save_best_model_curves(
        histories[best_entry["label"]],
        f"Best MLP ({best_entry['label']})",
        artifacts_dir / "best_model_curves.png",
    )
    save_confusion_matrix_plot(cm, artifacts_dir / "confusion_matrix.png")
    save_per_class_accuracy_plot(
        per_class,
        best_entry["test_acc"],
        artifacts_dir / "per_class_accuracy.png",
    )

    summary = {
        "architecture": {
            "depth": depth,
            "width": width,
            "dropout": dropout,
            "use_bn": use_bn,
            "lr": lr,
            "epochs": epochs,
            "seed": DEFAULT_SEED,
        },
        "best_activation": best_act,
        "results": results,
        "histories": histories,
        "per_class_accuracy": per_class,
        "top_mistakes": top_mistakes,
    }
    (artifacts_dir / "comparison_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
