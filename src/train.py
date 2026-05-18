"""
Training and validation loops for music genre classification.

Provides:
    train_one_epoch  — runs one epoch over the training DataLoader
    validate         — evaluates the model on the validation DataLoader
    train_model      — full training loop with checkpointing
"""

import os
import torch


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Run a single training epoch.

    Returns:
        avg_loss (float), accuracy (float in 0..1)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    """
    Evaluate the model on the validation set.

    Returns:
        avg_loss (float), accuracy (float in 0..1)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, optimizer, num_epochs,
                device, checkpoint_path=None):
    """
    Full training loop with per-epoch logging and optional checkpointing.

    Saves the model weights that achieved the best validation accuracy.

    Args:
        model:            PyTorch model
        train_loader:     DataLoader for training data
        val_loader:       DataLoader for validation data
        optimizer:        optimizer (AdamW / Adam)
        num_epochs:       total number of epochs
        device:           torch.device
        checkpoint_path:  file path to save the best model weights (optional)

    Returns:
        history dict with keys:
            'train_loss', 'train_acc', 'val_loss', 'val_acc'
    """
    criterion = torch.nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss:   {val_loss:.4f}  Acc: {val_acc:.4f}"
        )

        # Save checkpoint when validation accuracy improves
        if checkpoint_path and val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Checkpoint saved (val_acc={val_acc:.4f})")

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    return history
