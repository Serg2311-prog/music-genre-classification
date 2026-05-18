"""
Dataset loading and preprocessing for GTZAN music genre classification.

Expected data structure:
    data/images_original/
        blues/       (100 images)
        classical/   (100 images)
        country/     (100 images)
        disco/       (100 images)
        hiphop/      (100 images)
        jazz/        (100 images)
        metal/       (100 images)
        pop/         (100 images)
        reggae/      (100 images)
        rock/        (100 images)
"""

import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# 10 GTZAN genres in alphabetical order (matches folder names)
GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]


def get_cnn_transforms():
    """Transforms for the custom CNN (128x128 input)."""
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    return train_transform, val_transform


def get_efficientnet_transforms():
    """Transforms for EfficientNet B0 (224x224 input, ImageNet normalization)."""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def load_datasets(data_dir, train_transform, val_transform, val_split=0.2, seed=42):
    """
    Load full dataset, split into train/val subsets.

    Args:
        data_dir: path to folder containing genre subfolders
        train_transform: transforms applied to training images
        val_transform:   transforms applied to validation images
        val_split: fraction of data used for validation
        seed: random seed for reproducibility

    Returns:
        train_dataset, val_dataset
    """
    import torch
    from torch.utils.data import random_split, Subset

    # Load full dataset with train transforms first (to get labels / length)
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)

    total = len(full_dataset)
    val_size = int(total * val_split)
    train_size = total - val_size

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(total), [train_size, val_size], generator=generator
    )

    train_dataset = Subset(full_dataset, train_indices)

    # Val subset needs val_transform — create a second ImageFolder with val transforms
    full_val_dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)
    val_dataset = Subset(full_val_dataset, val_indices)

    return train_dataset, val_dataset


def get_dataloaders(data_dir, train_transform, val_transform,
                    batch_size=32, val_split=0.2, seed=42, num_workers=2):
    """
    Build train and validation DataLoaders.

    Returns:
        train_loader, val_loader, class_names
    """
    train_dataset, val_dataset = load_datasets(
        data_dir, train_transform, val_transform, val_split, seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # Class names come from the underlying ImageFolder
    class_names = train_dataset.dataset.classes

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"Classes ({len(class_names)}): {class_names}")

    return train_loader, val_loader, class_names
