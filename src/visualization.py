"""
Visualization utilities for training history and evaluation results.

Provides:
    plot_training_history  — loss and accuracy curves
    plot_confusion_matrix  — heatmap of the confusion matrix
    plot_model_comparison  — bar chart comparing model accuracies
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_training_history(history, title="Training History", save_path=None):
    """
    Plot training and validation loss / accuracy over epochs.

    Args:
        history:    dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        title:      figure title
        save_path:  if provided, saves the figure to this path
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14)

    # Loss curves
    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", save_path=None):
    """
    Plot a labelled heatmap of the confusion matrix.

    Args:
        cm:           confusion matrix array of shape (n_classes, n_classes)
        class_names:  list of class name strings
        title:        figure title
        save_path:    if provided, saves the figure to this path
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalize so colors reflect per-class recall
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    sns.heatmap(
        cm_normalized,
        annot=cm,           # show raw counts
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_model_comparison(results, save_path=None):
    """
    Bar chart comparing validation accuracy across models.

    Args:
        results:    dict mapping model name -> accuracy (float in [0,1])
                    e.g. {"CNN": 0.60, "EfficientNet B0": 0.70}
        save_path:  if provided, saves the figure to this path
    """
    names = list(results.keys())
    accs = [v * 100 for v in results.values()]

    colors = ["steelblue", "darkorange", "seagreen"][:len(names)]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, accs, color=colors, edgecolor="black", width=0.5)

    # Annotate bar values
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    ax.set_title("Model Comparison — Validation Accuracy", fontsize=14)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()
