"""
Main Entry Point
================
Jalankan file ini untuk memulai training model.

Usage:
    python main.py
    python main.py --config configs/config.json
"""

import argparse
import json
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

from src.models.neural_net import CNNModel
from src.training.trainer import Trainer
from src.utils.helpers import get_device, count_parameters, plot_training_history, set_seed


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return json.load(f)


def main(config_path: str = "configs/config.json"):
    # Load konfigurasi
    config = load_config(config_path)
    set_seed(config.get("seed", 42))

    device = get_device()

    # =====================
    # Dataset (contoh: MNIST)
    # =====================
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    full_train = datasets.MNIST("data/raw", train=True, download=True, transform=transform)
    test_set   = datasets.MNIST("data/raw", train=False, download=True, transform=transform)

    # Train/Val split
    val_size   = int(0.2 * len(full_train))
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_set,   batch_size=config["batch_size"], shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_set,  batch_size=config["batch_size"], shuffle=False, num_workers=2)

    print(f"\nDataset: MNIST")
    print(f"Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}\n")

    # =====================
    # Model
    # =====================
    model = CNNModel(in_channels=1, num_classes=10)
    print("📐 Arsitektur Model:")
    print(model)
    print()
    count_parameters(model)
    print()

    # =====================
    # Training
    # =====================
    trainer = Trainer(model, device, config)
    history = trainer.fit(train_loader, val_loader, save_dir="checkpoints")

    # =====================
    # Evaluasi
    # =====================
    from src.utils.helpers import evaluate_model, plot_confusion_matrix
    class_names = [str(i) for i in range(10)]

    print("\n🔍 Evaluasi pada Test Set:")
    preds, targets = evaluate_model(model, test_loader, device, class_names)
    plot_training_history(history, save_path="checkpoints/training_history.png")
    plot_confusion_matrix(targets, preds, class_names, save_path="checkpoints/confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deep Learning Training Pipeline")
    parser.add_argument("--config", type=str, default="configs/config.json")
    args = parser.parse_args()
    main(args.config)
