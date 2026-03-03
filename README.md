# Brain Cancer Detection using SNN (Spiking Neural Network)

A deep learning pipeline that trains a **ResNet50** (ANN) on brain cancer MRI images and then converts it to a **Spiking Neural Network (SNN)** using [SpikingJelly](https://github.com/fangwei123456/spikingjelly) for biologically-inspired, energy-efficient inference.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup & Installation](#setup--installation)
- [Dataset Preparation](#dataset-preparation)
- [Configuration](#configuration)
- [Running the Script](#running-the-script)
- [Outputs](#outputs)
- [Key Hyperparameters](#key-hyperparameters)

---

## Overview

| Component | Details |
|---|---|
| Base Model | ResNet50 (pretrained on ImageNet) |
| Transfer Learning | `layer4` + `fc` fine-tuned; all earlier layers frozen |
| SNN Conversion | `ann2snn.Converter` with `Max` normalization mode |
| Biological Timesteps | T = 50 |
| Input Size | 128 × 128 RGB |
| Optimizer | Adam (lr = 0.0001) |
| Loss | CrossEntropyLoss |
| Epochs | 7 |

---

## Pipeline

```
MRI Images
    │
    ▼
┌─────────────────────────────┐
│  BrainCancerDataset         │
│  - Resize to 128×128        │
│  - Brightness/Contrast Aug  │  ← train only
│  - Normalize (ImageNet)     │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  ResNet50 (ANN)             │
│  - ImageNet pretrained      │
│  - Fine-tune layer4 + fc    │
│  - Train for 7 epochs       │
└────────────┬────────────────┘
             │  ann2snn.Converter (mode='Max')
             ▼
┌─────────────────────────────┐
│  SNN Model                  │
│  - Leaky Integrate-and-Fire │
│  - T=50 timesteps           │
│  - Spike rate voting        │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Evaluation & Reports       │
│  - Classification Report    │
│  - Confusion Matrix         │
│  - Multi-class ROC Curve    │
└─────────────────────────────┘
```

---

## Project Structure

```
Brain-caner-detection/
│
├── src/
│   └── train_evaluate.py       # Main training + SNN conversion + evaluation script
│
├── data/
│   └── README.md               # Instructions for placing the dataset
│
├── outputs/                    # Saved plots and model weights land here
│   ├── snn_confusion_matrix.png
│   ├── snn_roc_curve.png
│   ├── Brain_Cancer_snn_weights.pth
│   └── Brain_Cancer_snn_full.pth
│
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended; CPU fallback is supported)

---

## Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/Anjishnu-Pal/Brain-caner-detection.git
cd Brain-caner-detection

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Preparation

Download the dataset from Kaggle and place it inside the project root following the structure below.

**Dataset:** [https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset)

See [data/README.md](data/README.md) for full details.

```
Brain_Cancer_testtrainsplit1/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── no_tumor  
└── test/
    ├── glioma/
    ├── meningioma/
    ├── no_tumor
```

---

## Configuration

All tunable parameters are at the top of [`src/train_evaluate.py`](src/train_evaluate.py):

```python
TRAIN_DIR          = './Brain_Cancer_testtrainsplit1/train'
TEST_DIR           = './Brain_Cancer_testtrainsplit1/test'
SAVE_PATH_WEIGHTS  = './Brain_Cancer_snn_weights.pth'
SAVE_PATH_FULL     = './Brain_Cancer_snn_full.pth'

IMAGE_SIZE = 128
BATCH_SIZE = 20
EPOCHS     = 7
T          = 50   # SNN biological timesteps
```

---

## Running the Script

```bash
python src/train_evaluate.py
```

The script will:
1. Load and augment training images
2. Fine-tune ResNet50 (ANN) for `EPOCHS` epochs
3. Convert the trained ANN to an SNN via SpikingJelly
4. Evaluate the SNN over `T` timesteps on the test set
5. Save model weights and generate evaluation plots

---

## Outputs

| File | Description |
|---|---|
| `Brain_Cancer_snn_weights.pth` | SNN state dict (weights only) |
| `Brain_Cancer_snn_full.pth` | Full SNN model object |
| `snn_confusion_matrix.png` | Confusion matrix heatmap |
| `snn_roc_curve.png` | Multi-class one-vs-rest ROC curves with AUC |

---

## Key Hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| `IMAGE_SIZE` | 128 | Input image resolution (px) |
| `BATCH_SIZE` | 20 | Mini-batch size |
| `EPOCHS` | 7 | ANN fine-tuning epochs |
| `T` | 50 | SNN simulation timesteps |
| `lr` | 0.0001 | Adam learning rate |
| Frozen layers | `layer1–3` | Only `layer4` + `fc` are trainable |
| SNN mode | `Max` | Threshold normalization strategy |

This is a brain cancer detection system which detect brain cancer from MRI radiographic picture of human brain.

The accuracy of the model is too low now so we try to optimize the model to increase the accuracy of the model.
