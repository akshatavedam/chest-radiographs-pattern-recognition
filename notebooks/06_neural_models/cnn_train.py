import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,classification_report


# SETTINGS

TRAIN_CSV  = "./data/metadata/split_before_patient_aware/train_patient_aware_2to1.csv"
VAL_CSV    = "./data/metadata/split_before_patient_aware/val_no_resample.csv"
TEST_CSV   = "./data/metadata/split_before_patient_aware/test_no_resample.csv"
IMAGES_DIR = "./data/image_data/images_224"

IMAGE_SIZE    = 224
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LEARNING_RATE = 0.001

SAVE_PATH = "./reports/results/best_cnn_model.pth"


LABEL_MAP = {"Normal": 0, "Pneumonia": 1}


def get_device():
    if torch.backends.mps.is_available():
        print("Using Mac GPU (MPS)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using NVIDIA GPU (CUDA)")
        return torch.device("cuda")
    else:
        print("Using CPU")
        return torch.device("cpu")


class LungDataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        df = pd.read_csv(csv_path)
        df["full_path"] = df["new_image_id"].apply(lambda x: os.path.join(images_dir, x))
        before = len(df)
        df = df[df["full_path"].apply(os.path.exists)].reset_index(drop=True)
        if before != len(df):
            print(f"  Warning: {before - len(df)} images in CSV not found on disk")
        self.df        = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(row["full_path"]).convert("L")
        if self.transform:
            img = self.transform(img)
        label = LABEL_MAP[row["label"]]
        return img, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )
    def forward(self, x):
        return self.classifier(self.block3(self.block2(self.block1(x))))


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


def get_probs(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(device)
            outputs = model(images).squeeze(1)
            probs   = torch.sigmoid(outputs)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)

def print_metrics(name, probs, labels, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")
    print(classification_report(labels, preds, target_names=["Normal", "Pneumonia"]))
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Pneumonia")
    print(f"  Actual Normal      {tn:<18} {fp}")
    print(f"  Actual Pneumonia   {fn:<18} {tp}")
    auc  = roc_auc_score(labels, probs)
    auprc = average_precision_score(labels, probs)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\nAUROC:        {auroc:.4f} ")
    print(f"AUPRC:        {auprc:.4f} ")
    print(f"Sensitivity:  {sens:.1%}")
    print(f"Specificity:  {spec:.1%} ")
    return auc,auprc


def main():
    print("=" * 55)
    print("  SMALL CNN — PNEUMONIA CLASSIFICATION")
    print("=" * 55)

    device = get_device()

    # Datasets
    train_ds = LungDataset(TRAIN_CSV, IMAGES_DIR, train_transform)
    val_ds   = LungDataset(VAL_CSV,   IMAGES_DIR, eval_transform)
    test_ds  = LungDataset(TEST_CSV,  IMAGES_DIR, eval_transform)
    print(f"  Train: {len(train_ds)} images")
    print(f"  Val:   {len(val_ds)} images")
    print(f"  Test:  {len(test_ds)} images")

    # Class imbalance weight
    train_df    = pd.read_csv(TRAIN_CSV)
    n_normal    = (train_df["label"] == "Normal").sum()
    n_pneumonia = (train_df["label"] == "Pneumonia").sum()
    pos_weight  = torch.tensor([n_normal / n_pneumonia], dtype=torch.float).to(device)
    print(f"\nClass balance: {n_normal} Normal, {n_pneumonia} Pneumonia")
    print(f"pos_weight = {pos_weight.item():.2f}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = SmallCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}\n")

    # Training loop
    print(f"Training for {NUM_EPOCHS} epochs, saving best to: {SAVE_PATH}")
    print(f"{'Epoch':<8} {'Train Loss':<14} {'Val AUC'}")
    print("─" * 36)

    best_val_auc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        val_probs, val_labels = get_probs(model, val_loader, device)
        val_auc = roc_auc_score(val_labels, val_probs)

        scheduler.step(1 - val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), SAVE_PATH)
            flag = " ← best saved"
        else:
            flag = ""

        print(f"Epoch {epoch:<4} loss={train_loss:.4f}      AUC={val_auc:.4f}{flag}")

    # Final evaluation
    print(f"\n{'='*55}")
    print(f"  LOADING BEST MODEL (val AUC={best_val_auc:.4f})")
    print(f"{'='*55}")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))

    val_probs,  val_labels  = get_probs(model, val_loader,  device)
    test_probs, test_labels = get_probs(model, test_loader, device)

    print_metrics("VALIDATION SET", val_probs,  val_labels)
    print_metrics("TEST SET",       test_probs, test_labels)

    print(f"\nBest model saved to: {SAVE_PATH}")
    
if __name__ == "__main__":
    main()
