# 🧠 Deep Learning Project

Project deep learning menggunakan PyTorch dengan arsitektur Neural Network yang modular dan siap produksi.

## 📁 Struktur Project

```
deep-learning-project/
│
├── configs/
│   └── config.json          # Konfigurasi hyperparameter
│
├── data/
│   ├── raw/                 # Dataset mentah
│   └── processed/           # Dataset setelah preprocessing
│
├── src/
│   ├── models/
│   │   └── neural_net.py    # Definisi arsitektur model (CNN, FeedForward)
│   ├── training/
│   │   └── trainer.py       # Training loop, optimizer, scheduler
│   └── utils/
│       └── helpers.py       # Helper: visualisasi, evaluasi, seeding
│
├── notebooks/               # Jupyter notebooks eksplorasi
├── checkpoints/             # Model tersimpan otomatis (git-ignored)
├── tests/                   # Unit tests
├── main.py                  # Entry point utama
├── requirements.txt         # Dependencies
└── README.md
```

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/username/deep-learning-project.git
cd deep-learning-project
pip install -r requirements.txt
```

### 2. Jalankan Training

```bash
python main.py
```

Atau dengan konfigurasi custom:

```bash
python main.py --config configs/config.json
```

## ⚙️ Konfigurasi

Edit `configs/config.json` untuk menyesuaikan hyperparameter:

```json
{
  "seed": 42,
  "batch_size": 64,
  "epochs": 30,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "dropout_rate": 0.3
}
```

## 🏗️ Arsitektur Model

### CNNModel
- 3 Convolutional Blocks (Conv → BatchNorm → ReLU → MaxPool)
- Adaptive Average Pooling
- Fully Connected Classifier dengan Dropout

### NeuralNet (Feed-forward)
- Hidden layers yang bisa dikonfigurasi
- Batch Normalization di setiap layer
- Dropout untuk regularisasi

## 📊 Fitur

- ✅ Training loop otomatis dengan logging
- ✅ Auto-save model terbaik berdasarkan validation loss
- ✅ Learning rate scheduler (ReduceLROnPlateau)
- ✅ Gradient clipping
- ✅ Confusion matrix & classification report
- ✅ Visualisasi kurva training
- ✅ Reproducibility dengan seed control

## 🔧 Extend Project

### Ganti Dataset

Edit bagian dataset di `main.py`:

```python
# Contoh: ganti dengan dataset kamu sendiri
from torchvision.datasets import CIFAR10
full_train = CIFAR10("data/raw", train=True, download=True, transform=transform)
```

### Tambah Model Baru

Buat file baru di `src/models/` dan import di `main.py`.

## 📦 Requirements

- Python >= 3.9
- PyTorch >= 2.0.0
- CUDA (opsional, untuk GPU)

## 📄 License

MIT License
