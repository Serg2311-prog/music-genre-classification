"""
Model evaluation utilities.

Provides:
    get_predictions  — collect all model predictions over a DataLoader
    compute_accuracy — overall accuracy
    compute_confusion_matrix — confusion matrix via sklearn
    evaluate_model   — convenience wrapper that prints a full report
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


def get_predictions(model, loader, device):
    """
    Run inference on the full DataLoader and collect ground-truth / predicted labels.

    Returns:
        all_labels (np.ndarray), all_preds (np.ndarray)
    """
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


def compute_accuracy(labels, preds):
    """Return overall accuracy as a float in [0, 1]."""
    return accuracy_score(labels, preds)


def compute_confusion_matrix(labels, preds, num_classes=10):
    """Return confusion matrix of shape (num_classes, num_classes)."""
    return confusion_matrix(labels, preds, labels=list(range(num_classes)))


def evaluate_model(model, loader, device, class_names):
    """
    Run full evaluation: prints accuracy and per-class classification report.

    Args:
        model:        trained PyTorch model
        loader:       validation / test DataLoader
        device:       torch.device
        class_names:  list of class name strings

    Returns:
        labels (np.ndarray), preds (np.ndarray), accuracy (float)
    """
    labels, preds = get_predictions(model, loader, device)
    accuracy = compute_accuracy(labels, preds)

    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n")
    print(classification_report(labels, preds, target_names=class_names))

    return labels, preds, accuracy
