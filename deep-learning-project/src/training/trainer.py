"""
Training Pipeline
=================
Script utama untuk melatih model deep learning.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Tuple
import json
import time


class Trainer:
    """
    Kelas trainer untuk mengelola proses training model.
    
    Args:
        model: PyTorch model
        device: 'cuda' atau 'cpu'
        config: Dictionary konfigurasi training
    """

    def __init__(self, model: nn.Module, device: str, config: dict):
        self.model = model.to(device)
        self.device = device
        self.config = config

        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("learning_rate", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4)
        )

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=5, factor=0.5
        )

        # History
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        self.best_val_loss = float("inf")

    def train_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """Satu epoch training."""
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / len(loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def validate(self, loader: DataLoader) -> Tuple[float, float]:
        """Validasi model."""
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for inputs, targets in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / len(loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, save_dir: str = "checkpoints"):
        """Jalankan full training loop."""
        os.makedirs(save_dir, exist_ok=True)
        epochs = self.config.get("epochs", 50)

        print(f"Training di: {self.device}")
        print(f"Epochs: {epochs}\n{'='*50}")

        for epoch in range(1, epochs + 1):
            start = time.time()

            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            self.scheduler.step(val_loss)

            # Simpan history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            elapsed = time.time() - start
            print(
                f"Epoch [{epoch:3d}/{epochs}] | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                f"Time: {elapsed:.1f}s"
            )

            # Simpan model terbaik
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                }, os.path.join(save_dir, "best_model.pth"))
                print(f"  ✅ Model terbaik tersimpan (val_loss: {val_loss:.4f})")

        # Simpan history
        with open(os.path.join(save_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)

        print(f"\n{'='*50}")
        print(f"Training selesai! Best Val Loss: {self.best_val_loss:.4f}")
        return self.history
