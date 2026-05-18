"""
Custom CNN for music genre classification from spectrograms.

Architecture:
    Conv2D(32) -> ReLU -> MaxPool
    Conv2D(64) -> ReLU -> MaxPool
    Conv2D(128) -> ReLU -> MaxPool
    Flatten
    Linear(256) -> ReLU -> Dropout(0.3)
    Linear(10)   <- output layer

Input: 128x128 RGB spectrogram images
Output: 10 genre classes
"""

import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 128 -> 64

            # Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 64 -> 32

            # Block 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 32 -> 16
        )

        # After 3 MaxPool2d(2,2) on a 128x128 input: 128 channels x 16 x 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
