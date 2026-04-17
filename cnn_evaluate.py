"""
cnn_evaluate.py
----------------
Loads the saved best_cnn_model.pth and evaluates it on ANY csv/image dataset.
Use this after cnn_train.py has been run.

HOW TO RUN:
    python cnn_evaluate.py

Edit EVAL_CSV and EVAL_NAME below to point to whichever dataset you want.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

# ═══════════════════════════════════════════════════════
# SETTINGS — edit these to evaluate on different datasets
# ═══════════════════════════════════════════════════════
MODEL_PATH = "./notebooks/best_cnn_model.pth"
IMAGES_DIR = "./data/image_data/images_224"

EVAL_CSV   = "./data/metadata/hidden_dataset.csv"    # ← change this to any CSV
EVAL_NAME  = "Hidden Dataset"          # ← label shown in results

# Label format in your CSV: "Normal"/"Pneumonia" (capital) or "normal"/"pneumonia"
LABEL_FORMAT = "auto"   # "auto" detects automatically, or set "capital" / "lower"
# ═══════════════════════════════════════════════════════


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


def main():
    print("=" * 55)
    print(f"  CNN EVALUATION: {EVAL_NAME}")
    print("=" * 55)

    # ── Device ─────────────────────────────────────────────
    device = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))
    print(f"Device: {device}")

    # ── Load model ─────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"\nERROR: model not found at {MODEL_PATH}")
        print("  Run cnn_train.py first.")
        return

    model = SmallCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from: {MODEL_PATH}")

    # ── Load CSV ───────────────────────────────────────────
    print(f"\nLoading {EVAL_CSV} ...")
    df = pd.read_csv(EVAL_CSV)
    df["full_path"] = df["new_image_id"].apply(lambda x: os.path.join(IMAGES_DIR, x))
    before = len(df)
    df = df[df["full_path"].apply(os.path.exists)].reset_index(drop=True)
    if before != len(df):
        print(f"  Warning: {before - len(df)} images not found on disk")
    print(f"  {len(df)} images found")

    # ── Detect label format ────────────────────────────────
    sample_label = str(df["label"].iloc[0])
    if LABEL_FORMAT == "auto":
        if sample_label in ("Normal", "Pneumonia"):
            label_map = {"Normal": 0, "Pneumonia": 1}
        else:
            label_map = {"normal": 0, "pneumonia": 1}
    elif LABEL_FORMAT == "capital":
        label_map = {"Normal": 0, "Pneumonia": 1}
    else:
        label_map = {"normal": 0, "pneumonia": 1}

    y_true = df["label"].map(label_map).values
    print(f"  Labels: {dict(zip(*np.unique(y_true, return_counts=True)))}")

    # ── Run inference ──────────────────────────────────────
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    all_probs, all_preds = [], []
    with torch.no_grad():
        for _, row in df.iterrows():
            img    = Image.open(row["full_path"]).convert("L")
            tensor = transform(img).unsqueeze(0).to(device)
            prob   = torch.sigmoid(model(tensor).squeeze()).item()
            all_probs.append(prob)
            all_preds.append(1 if prob >= 0.5 else 0)

    probs = np.array(all_probs)
    preds = np.array(all_preds)

    # ── Print results ──────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  RESULTS: {EVAL_NAME}")
    print(f"{'─'*55}")
    print(classification_report(y_true, preds, target_names=["Normal", "Pneumonia"]))

    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    print("Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Pneumonia")
    print(f"  Actual Normal      {tn:<18} {fp}")
    print(f"  Actual Pneumonia   {fn:<18} {tp}")

    try:
        auc  = roc_auc_score(y_true, probs)
        print(f"\nAUC-ROC:      {auc:.4f}")
    except Exception:
        print("\nAUC-ROC: could not compute (need both classes in dataset)")

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"Sensitivity:  {sens:.1%}  (pneumonia cases caught)")
    print(f"Specificity:  {spec:.1%}  (normal cases correctly cleared)")
    print("\n✅ Done.")


if __name__ == "__main__":
    main()
