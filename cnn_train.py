"""
cnn_train.py
-------------
Small CNN for Pneumonia vs Normal classification.
Trains on train_resampled_sourceaware.csv, evaluates on test.csv.

HOW TO RUN:
    python cnn_train.py
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

# ═══════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════
TRAIN_CSV     = "./data/metadata/train_resampled_patientaware.csv"
TEST_CSV      = "./data/metadata/test.csv"
IMAGES_DIR    = "./data/image_data/images_224"
IMAGE_SIZE    = 224
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LEARNING_RATE = 0.001
SAVE_PATH     = "./best_cnn_model.pth"
# ═══════════════════════════════════════════════════════


def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Mac GPU (MPS) ✅")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using NVIDIA GPU (CUDA) ✅")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU found — training will be slower)")
    return device


class LungDataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        df = pd.read_csv(csv_path)
        df["full_path"] = df["new_image_id"].apply(lambda x: os.path.join(images_dir, x))
        before = len(df)
        df = df[df["full_path"].apply(os.path.exists)].reset_index(drop=True)
        after = len(df)
        if before != after:
            print(f"  Warning: {before - after} images listed in CSV but not found on disk")
        self.df        = df
        self.transform = transform
        self.label_map = {"Normal": 0, "Pneumonia": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(row["full_path"]).convert("L")
        if self.transform:
            img = self.transform(img)
        label = self.label_map[row["label"]]
        return img, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


class SmallCNN(nn.Module):
    def __init__(self):
        super(SmallCNN, self).__init__()

        # Block 1: detects basic edges — 224×224 → 112×112
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        # Block 2: detects textures — 112×112 → 56×56
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        # Block 3: detects complex patterns — 56×56 → 28×28
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        # Classifier: 128×28×28 → single prediction
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().to(device)
        outputs = model(images).squeeze(1)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_probs  = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(device)
            outputs = model(images).squeeze(1)
            probs   = torch.sigmoid(outputs)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)


def print_metrics(probs, labels, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    print(classification_report(labels, preds, target_names=["Normal", "Pneumonia"]))
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Pneumonia")
    print(f"  Actual Normal      {tn:<18} {fp}")
    print(f"  Actual Pneumonia   {fn:<18} {tp}")
    auc         = roc_auc_score(labels, probs)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\nAUC-ROC:      {auc:.4f}")
    print(f"Sensitivity:  {sensitivity:.1%}  (pneumonia cases caught)")
    print(f"Specificity:  {specificity:.1%}  (normal cases correctly cleared)")
    return auc


def main():
    print("=" * 55)
    print("  SMALL CNN — PNEUMONIA CLASSIFICATION")
    print("=" * 55)

    device = get_device()

    print("\nLoading datasets...")
    train_dataset = LungDataset(TRAIN_CSV, IMAGES_DIR, transform=train_transform)
    test_dataset  = LungDataset(TEST_CSV,  IMAGES_DIR, transform=test_transform)
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Test:  {len(test_dataset)} images")

    # Class imbalance weight
    train_df    = pd.read_csv(TRAIN_CSV)
    n_normal    = (train_df["label"] == "Normal").sum()
    n_pneumonia = (train_df["label"] == "Pneumonia").sum()
    pos_weight  = torch.tensor([n_normal / n_pneumonia], dtype=torch.float).to(device)
    print(f"\nClass imbalance: {n_normal} Normal, {n_pneumonia} Pneumonia")
    print(f"pos_weight = {pos_weight.item():.2f}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = SmallCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # verbose removed — caused error on newer PyTorch versions
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    print(f"(ResNet-50 has ~25,000,000 for comparison)\n")

    print(f"Training for {NUM_EPOCHS} epochs...")
    print(f"{'Epoch':<8} {'Train Loss':<14} {'Test AUC'}")
    print("─" * 36)

    best_auc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        probs, labels = evaluate(model, test_loader, device)
        auc = roc_auc_score(labels, probs)
        scheduler.step(1 - auc)

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), SAVE_PATH)
            flag = " ← best"
        else:
            flag = ""

        print(f"Epoch {epoch:<4} loss={train_loss:.4f}      AUC={auc:.4f}{flag}")

    print(f"\n{'='*55}")
    print(f"  FINAL RESULTS (best model, AUC={best_auc:.4f})")
    print(f"{'='*55}\n")

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    probs, labels = evaluate(model, test_loader, device)
    print_metrics(probs, labels)

    print(f"\nBest model saved to: {SAVE_PATH}")
    print("✅ Done.")


if __name__ == "__main__":
    main()
