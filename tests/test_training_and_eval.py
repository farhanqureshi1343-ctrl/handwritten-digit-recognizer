"""Unit tests for training loop, checkpointing, and Lab 8 evaluation metrics."""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from src.config import set_seed
from src.data import make_loader
from src.evaluate import (
    compute_confusion_analysis,
    compute_per_class_accuracy,
    evaluate_model,
    get_predictions,
)
from src.inference import load_trained_model
from src.models import build_mlp_model
from src.train import train_model


def _make_separable_synthetic_loaders():
    """Create a small linearly separable 10-class 28x28 dataset for fast offline tests."""
    set_seed(7)
    x_list, y_list = [], []
    for cls in range(10):
        base = torch.zeros(12, 28, 28)
        base[:, cls * 2 : cls * 2 + 2, 4:24] = 1.0
        noise = 0.05 * torch.randn_like(base)
        x_list.append((base + noise).clamp(0.0, 1.0))
        y_list.append(torch.full((12,), cls, dtype=torch.long))
    x = torch.cat(x_list, dim=0)
    y = torch.cat(y_list, dim=0)
    train_loader = make_loader(x[:90], y[:90], batch_size=16, shuffle=True)
    val_loader = make_loader(x[90:], y[90:], batch_size=16, shuffle=False)
    return train_loader, val_loader


def test_train_model_saves_and_reloads_checkpoint(tmp_path: Path) -> None:
    # Train on fake data for 6 epochs and check accuracy improves and weights reload.
    train_loader, val_loader = _make_separable_synthetic_loaders()
    set_seed(42)
    model = build_mlp_model(depth=2, width=32, activation="relu", dropout=0.0, use_bn=True)
    ckpt_path = tmp_path / "mlp_relu.pt"

    history = train_model(
        model,
        train_loader,
        val_loader,
        epochs=6,
        lr=0.01,
        device=torch.device("cpu"),
        checkpoint_path=ckpt_path,
        verbose=False,
    )

    assert len(history["train_loss"]) == 6
    assert history["train_acc"][-1] > history["train_acc"][0]
    assert ckpt_path.exists()

    reloaded = load_trained_model(ckpt_path, device=torch.device("cpu"))
    loss, acc = evaluate_model(reloaded, val_loader, nn.CrossEntropyLoss(), torch.device("cpu"))
    assert loss >= 0.0
    assert 0.0 <= acc <= 100.0


def test_per_class_and_confusion_analysis() -> None:
    # Check per-digit accuracy and confusion matrix counts on a tiny 6-sample example.
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])

    rows = compute_per_class_accuracy(y_true, y_pred, num_classes=3)
    assert rows[0]["accuracy_pct"] == 50.0
    assert rows[1]["accuracy_pct"] == 100.0
    assert rows[2]["accuracy_pct"] == 50.0

    cm, mistakes = compute_confusion_analysis(y_true, y_pred, num_classes=3, top_k=3)
    assert cm.shape == (3, 3)
    assert cm.sum() == 6
    assert len(mistakes) == 2


def test_get_predictions_returns_valid_probabilities() -> None:
    # Verify Softmax probabilities sum to 1.0 for every sample.
    _, val_loader = _make_separable_synthetic_loaders()
    model = build_mlp_model(depth=1, width=16, activation="sigmoid", dropout=0.0, use_bn=False)
    y_true, y_pred, y_prob = get_predictions(model, val_loader, torch.device("cpu"))
    assert len(y_true) == len(y_pred) == len(y_prob) == 30
    assert y_prob.shape == (30, 10)
    assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-5)
