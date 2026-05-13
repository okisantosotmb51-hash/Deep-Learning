"""
Neural Network Model Definition
================================
Modular deep learning model menggunakan PyTorch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralNet(nn.Module):
    """
    Feed-forward Neural Network yang fleksibel.
    
    Args:
        input_size (int): Ukuran input layer
        hidden_sizes (list): List ukuran hidden layers
        output_size (int): Ukuran output layer
        dropout_rate (float): Dropout rate untuk regularisasi
    """

    def __init__(self, input_size: int, hidden_sizes: list, output_size: int, dropout_rate: float = 0.3):
        super(NeuralNet, self).__init__()

        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate)

        # Input layer
        prev_size = input_size

        # Hidden layers
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.batch_norms.append(nn.BatchNorm1d(hidden_size))
            prev_size = hidden_size

        # Output layer
        self.output_layer = nn.Linear(prev_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, bn in zip(self.layers, self.batch_norms):
            x = layer(x)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)

        return self.output_layer(x)


class CNNModel(nn.Module):
    """
    Convolutional Neural Network untuk data gambar.
    
    Args:
        in_channels (int): Jumlah channel input (1=grayscale, 3=RGB)
        num_classes (int): Jumlah kelas output
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super(CNNModel, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return self.classifier(x)
