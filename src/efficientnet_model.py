"""
EfficientNet B0 with transfer learning for music genre classification.

Strategy:
    - Load EfficientNet B0 pretrained on ImageNet
    - Freeze the backbone (feature extractor)
    - Replace the classifier head with a new Linear(10) layer

Input:  224x224 RGB spectrogram images
Output: 10 genre classes
"""

import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


def build_efficientnet(num_classes=10, freeze_backbone=True):
    """
    Load pretrained EfficientNet B0 and adapt it for genre classification.

    Args:
        num_classes: number of output classes (10 for GTZAN)
        freeze_backbone: if True, all parameters except the classifier are frozen

    Returns:
        model ready for fine-tuning
    """
    # Load pretrained weights from ImageNet
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # EfficientNet B0 classifier: [Dropout, Linear(1280, 1000)]
    # Replace with a new head for 10 classes
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    # Explicitly make the new classifier head trainable
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model
