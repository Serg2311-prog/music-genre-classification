# Music Genre Classification from Spectrograms

An educational Deep Learning project that classifies music genres from spectrogram images using PyTorch.

Two models are trained and compared:

| Model | Input | Optimizer | Epochs | Expected accuracy |
|-------|-------|-----------|--------|-------------------|
| Custom CNN (from scratch) | 128×128 | AdamW | 50 | 55–65% |
| EfficientNet B0 (transfer learning) | 224×224 | Adam | 30 | 65–75% |

**Dataset:** [GTZAN Music Genre Spectrogram Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)  
10 genres × 100 spectrogram images = 1 000 images total.

---

## Project structure

```
music-genre-classification/
├── README.md
├── requirements.txt
├── final_project.ipynb      ← main notebook (intro → training → evaluation → comparison)
├── data/
│   └── images_original/     ← GTZAN spectrogram images (not committed)
│       ├── blues/
│       ├── classical/
│       ├── country/
│       ├── disco/
│       ├── hiphop/
│       ├── jazz/
│       ├── metal/
│       ├── pop/
│       ├── reggae/
│       └── rock/
├── models/                  ← saved checkpoints (not committed)
│   ├── cnn_best.pth
│   └── efficientnet_best.pth
├── results/                 ← saved plots (not committed)
│   ├── cnn_training.png
│   ├── cnn_confusion.png
│   ├── efficientnet_training.png
│   ├── efficientnet_confusion.png
│   └── model_comparison.png
└── src/
    ├── dataset.py           ← data loading, transforms, DataLoaders
    ├── cnn_model.py         ← CNN architecture
    ├── efficientnet_model.py← EfficientNet B0 + frozen backbone
    ├── train.py             ← training & validation loops, checkpointing
    ├── evaluate.py          ← accuracy, confusion matrix, classification report
    └── visualization.py     ← training curves, confusion matrix heatmap, bar chart
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download the GTZAN spectrogram images from Kaggle and place them under `data/images_original/` so each genre has its own subfolder.

### 3. Run the notebook

```bash
jupyter notebook final_project.ipynb
```

Run all cells from top to bottom. Training takes ~5 min on a GPU (longer on CPU).

---

## Source module responsibilities

| File | Responsibility |
|------|---------------|
| `src/dataset.py` | `ImageFolder` loading, 80/20 train/val split, DataLoader creation |
| `src/cnn_model.py` | 3-block CNN → FC(256) → Dropout → FC(10) |
| `src/efficientnet_model.py` | Pretrained EfficientNet B0, frozen backbone, new 10-class head |
| `src/train.py` | `train_one_epoch`, `validate`, `train_model` with checkpointing |
| `src/evaluate.py` | `get_predictions`, `compute_accuracy`, `compute_confusion_matrix`, `evaluate_model` |
| `src/visualization.py` | Training curves, confusion matrix heatmap, model comparison bar chart |

---

## CNN architecture

```
Input: (B, 3, 128, 128)

Conv2d(3→32, 3×3)  → ReLU → MaxPool2d(2)   # → (B, 32, 64, 64)
Conv2d(32→64, 3×3) → ReLU → MaxPool2d(2)   # → (B, 64, 32, 32)
Conv2d(64→128,3×3) → ReLU → MaxPool2d(2)   # → (B, 128, 16, 16)

Flatten                                      # → (B, 32768)
Linear(32768 → 256) → ReLU → Dropout(0.3)
Linear(256 → 10)                             # logits
```

## EfficientNet B0 (transfer learning)

- Weights: ImageNet1K V1 (pretrained)
- Backbone: **frozen** — no gradient updates
- Classifier head: replaced with `Dropout(0.2) → Linear(1280, 10)`
- Only the ~12 800 head parameters are trained
