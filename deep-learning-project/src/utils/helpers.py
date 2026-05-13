"""
Utility Functions
=================
Helper functions untuk preprocessing, visualisasi, dan evaluasi.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


def get_device() -> str:
    """Deteksi device yang tersedia (GPU/CPU)."""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ GPU tersedia: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("⚠️  GPU tidak tersedia, menggunakan CPU")
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """Hitung jumlah parameter model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameter   : {total:,}")
    print(f"Parameter Trainable: {trainable:,}")
    return trainable


def plot_training_history(history: dict, save_path: str = None):
    """Visualisasi kurva training dan validasi."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss", color="#2196F3")
    axes[0].plot(history["val_loss"], label="Val Loss", color="#F44336")
    axes[0].set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train Acc", color="#4CAF50")
    axes[1].plot(history["val_acc"], label="Val Acc", color="#FF9800")
    axes[1].set_title("Training & Validation Accuracy", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot tersimpan: {save_path}")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names: list = None, save_path: str = None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names or range(len(cm)),
        yticklabels=class_names or range(len(cm)),
        ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def evaluate_model(model, loader, device: str, class_names: list = None):
    """Evaluasi model dan tampilkan classification report."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())

    print("\n📊 Classification Report:")
    print(classification_report(all_targets, all_preds, target_names=class_names))
    return np.array(all_preds), np.array(all_targets)


def set_seed(seed: int = 42):
    """Set random seed untuk reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🌱 Random seed diset: {seed}")
