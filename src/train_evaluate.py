import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageEnhance
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from spikingjelly.activation_based import ann2snn
from spikingjelly.activation_based import functional

# ==========================================
# 1. PARAMETERS & PATHS
# ==========================================
# UPDATE THESE PATHS TO YOUR LOCAL FOLDERS
TRAIN_DIR = './Brain_Cancer_testtrainsplit1/train'
TEST_DIR = './Brain_Cancer_testtrainsplit1/test'
SAVE_PATH_WEIGHTS = './Brain_Cancer_snn_weights.pth'
SAVE_PATH_FULL = './Brain_Cancer_snn_full.pth'

IMAGE_SIZE = 128
BATCH_SIZE = 20
EPOCHS = 7
T = 50 # Number of biological timesteps

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. DATASET DEFINITION
# ==========================================
class BrainCancerDataset(Dataset):
    def __init__(self, paths, labels, unique_labels, is_train=True):
        self.paths = paths
        self.labels = labels
        self.unique_labels = unique_labels
        self.is_train = is_train
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label_idx = self.unique_labels.index(self.labels[idx])
       
        image = Image.open(path).convert('RGB')
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
       
        if self.is_train:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
           
        image_np = np.array(image) / 255.0
        image_tensor = torch.tensor(image_np, dtype=torch.float32).permute(2, 0, 1)
        image_tensor = self.normalize(image_tensor)
       
        return image_tensor, torch.tensor(label_idx, dtype=torch.long)

# ==========================================
# 3. MAIN EXECUTION BLOCK
# ==========================================
def main():
    print(f"Running on: {device}")

    # --- Load Paths & Labels ---
    unique_labels = sorted(os.listdir(TRAIN_DIR))
    NUM_CLASSES = len(unique_labels)
    print(f"Found {NUM_CLASSES} classes: {unique_labels}")

    train_paths, train_labels = [], []
    for label in unique_labels:
        for image in os.listdir(os.path.join(TRAIN_DIR, label)):
            train_paths.append(os.path.join(TRAIN_DIR, label, image))
            train_labels.append(label)
    train_paths, train_labels = shuffle(train_paths, train_labels)

    test_paths, test_labels = [], []
    for label in unique_labels:
        for image in os.listdir(os.path.join(TEST_DIR, label)):
            test_paths.append(os.path.join(TEST_DIR, label, image))
            test_labels.append(label)
    test_paths, test_labels = shuffle(test_paths, test_labels)

    # --- Create DataLoaders ---
    # num_workers=2 speeds up local data loading by using multiple CPU cores
    train_dataset = BrainCancerDataset(train_paths, train_labels, unique_labels, is_train=True)
    test_dataset = BrainCancerDataset(test_paths, test_labels, unique_labels, is_train=False)

    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # --- Build Continuous ResNet50 ---
    ann_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    for param in ann_model.parameters():
        param.requires_grad = False
    for param in ann_model.layer4.parameters():
        param.requires_grad = True

    num_ftrs = ann_model.fc.in_features
    ann_model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
    ann_model = ann_model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(ann_model.parameters(), lr=0.0001)

    # --- Train ANN ---
    print("\nStarting ANN Training...")
    for epoch in range(EPOCHS):
        ann_model.train()
        running_loss = 0.0
        correct, total = 0, 0
       
        for images, labels in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(device), labels.to(device)
           
            optimizer.zero_grad()
            outputs = ann_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
           
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
           
        print(f"Loss: {running_loss/len(train_dataloader):.4f} | Accuracy: {100.*correct/total:.2f}%")

    # --- Convert to SNN ---
    print("\nConverting ResNet50 to SNN using SpikingJelly...")
    ann_model.eval()
    converter = ann2snn.Converter(mode='Max', dataloader=train_dataloader)
    snn_model = converter(ann_model)
    snn_model = snn_model.to(device)

    # --- Evaluate SNN ---
    print(f"\nRunning SNN Evaluation over {T} timesteps...")
    snn_model.eval()
    all_labels, all_preds, all_scores = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(test_dataloader, desc="Evaluating SNN"):
            images, labels = images.to(device), labels.to(device)
           
            functional.reset_net(snn_model)
            out_spikes_counter = torch.zeros((images.shape[0], NUM_CLASSES)).to(device)
           
            for t in range(T):
                out_spikes_counter += snn_model(images)
               
            predictions = out_spikes_counter.argmax(dim=1)
            scores = F.softmax(out_spikes_counter, dim=1)
           
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predictions.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_scores = np.array(all_scores)

    # --- Save Models ---
    torch.save(snn_model.state_dict(), SAVE_PATH_WEIGHTS)
    torch.save(snn_model, SAVE_PATH_FULL)
    print(f"\nModel saved to {SAVE_PATH_WEIGHTS}")

    # --- Metrics & Plots ---
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(all_labels, all_preds, target_names=unique_labels))

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=unique_labels, yticklabels=unique_labels)
    plt.title(f'SNN Confusion Matrix (T={T})')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('snn_confusion_matrix.png') # Saves the plot locally
    plt.show()

    # ROC Curve
    binarized_labels = label_binarize(all_labels, classes=range(NUM_CLASSES))
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'cyan']
   
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(binarized_labels[:, i], all_scores[:, i])
        roc_auc = auc(fpr, tpr)
        color = colors[i % len(colors)]
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'ROC curve of {unique_labels[i]} (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Multi-class ROC Curve - SNN (T={T})')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('snn_roc_curve.png') # Saves the plot locally
    plt.show()

if __name__ == '__main__':
    main()
