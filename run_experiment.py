"""CLI runner to train, compare activation functions, and evaluate on MNIST."""

import argparse
from src.config import DEFAULT_DEPTH, DEFAULT_DROPOUT, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_WIDTH
from src.train import run_activation_experiment


def parse_args() -> argparse.Namespace:
    # Read optional command-line settings like --epochs or --width.
    parser = argparse.ArgumentParser(
        description="Train PyTorch MLPs on MNIST and compare activation functions."
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Epochs per activation")
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="Number of hidden layers")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Neurons per hidden layer")
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT, help="Dropout probability")
    parser.add_argument("--no-bn", action="store_true", help="Disable BatchNorm1d layers")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Adam learning rate")
    return parser.parse_args()


def main() -> None:
    # Run training and evaluation across all activation functions.
    args = parse_args()
    summary = run_activation_experiment(
        epochs=args.epochs,
        depth=args.depth,
        width=args.width,
        dropout=args.dropout,
        use_bn=not args.no_bn,
        lr=args.lr,
    )

    # Print a clean comparison table sorted from highest to lowest validation accuracy.
    print("\n=== Activation Function Comparison (sorted by Best Val Accuracy) ===")
    header = (
        f"{'Activation':<18} {'Params':>9} {'Best Ep':>7} "
        f"{'Val Acc':>9} {'Test Acc':>9} {'Test Loss':>10} {'Gap':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in summary["results"]:
        print(
            f"{row['label']:<18} {row['parameters']:>9,} {row['best_epoch']:>7d} "
            f"{row['best_val_acc']:>8.2f}% {row['test_acc']:>8.2f}% "
            f"{row['test_loss']:>10.4f} {row['overfit_gap_pct']:>6.2f}%"
        )

    # Print the winning model and the top digit pairs confused on the test set.
    print(f"\nWinner: {summary['best_activation']} (saved to artifacts/best_model.pt)")
    print("Top confused digit pairs on test set:")
    for item in summary["top_mistakes"]:
        print(
            f"  {item['count']:3d}x: true '{item['true_digit']}' "
            f"predicted as '{item['predicted_digit']}'"
        )


if __name__ == "__main__":
    main()
