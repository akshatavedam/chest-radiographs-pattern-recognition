"""
model_comparison.py
-------------------
Creates combined ROC/PRC plots comparing all 6 models:
- HOG+PCA+SVM, HOG+PCA+RF (classical)
- CNN, ResNet (neural)
- INT+SVM, INT+RF (baseline)

HOW TO RUN:
    python reports/model_comparison.py
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

import joblib
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(".")
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Data paths
TEST_CSV = PROJECT_ROOT / "data/metadata/split_before_patient_aware/test_no_resample.csv"
IMAGES_DIR = PROJECT_ROOT / "data/image_data/images_224"
PCA_FEATURES_DIR = PROJECT_ROOT / "data/processed_pca_features"
INTENSITY_FEATURES_DIR = PROJECT_ROOT / "data/processed_intensity_histogram"
MODELS_DIR = PROJECT_ROOT / "reports" / "models"

# ─────────────────────────────────────────────
# LOAD TEST DATA
# ─────────────────────────────────────────────
def load_test_data():
    print("Loading test data...")

    # Load metadata
    test_df = pd.read_csv(TEST_CSV)
    test_df["full_path"] = test_df["new_image_id"].apply(lambda x: str(IMAGES_DIR / x))
    test_df = test_df[test_df["full_path"].apply(os.path.exists)].reset_index(drop=True)
    test_df["y_true"] = (test_df["label"] == "Pneumonia").astype(int)

    # Load HOG+PCA features
    X_test_pca = np.load(PCA_FEATURES_DIR / "X_test_pca.npy")
    y_test_pca = np.load(PCA_FEATURES_DIR / "y_test.npy")

    # Load intensity features
    X_test_int = np.load(INTENSITY_FEATURES_DIR / "X_test.npy")
    y_test_int = np.load(INTENSITY_FEATURES_DIR / "y_test.npy")

    print(f"Test set: {len(test_df)} images")
    print(f"HOG+PCA features: {X_test_pca.shape}")
    print(f"Intensity features: {X_test_int.shape}")

    return test_df, X_test_pca, y_test_pca, X_test_int, y_test_int

# ─────────────────────────────────────────────
# LOAD MODELS AND GET PREDICTIONS
# ─────────────────────────────────────────────
def get_classical_predictions(X_test_pca, y_test_pca, X_test_int, y_test_int):
    """Get predictions from classical models."""
    print("Loading classical models...")

    # HOG+PCA models
    svm_hogpca = joblib.load(MODELS_DIR / "svm_hogpca_model.joblib")
    rf_hogpca = joblib.load(MODELS_DIR / "rf_hogpca_model.joblib")

    prob_svm_hogpca = svm_hogpca.predict_proba(X_test_pca)[:, 1]
    prob_rf_hogpca = rf_hogpca.predict_proba(X_test_pca)[:, 1]

    # Intensity models
    svm_int = joblib.load(MODELS_DIR / "svm_intensity_model.joblib")
    rf_int = joblib.load(MODELS_DIR / "rf_intensity_model.joblib")

    prob_svm_int = svm_int.predict_proba(X_test_int)[:, 1]
    prob_rf_int = rf_int.predict_proba(X_test_int)[:, 1]

    return {
        "HOG+PCA+SVM": (prob_svm_hogpca, y_test_pca),
        "HOG+PCA+RF": (prob_rf_hogpca, y_test_pca),
        "INT+SVM": (prob_svm_int, y_test_int),
        "INT+RF": (prob_rf_int, y_test_int),
    }

def get_neural_predictions(test_df):
    """Get predictions from neural models."""
    print("Loading neural models...")

    device = torch.device("cpu")  # Use CPU for inference

    # CNN model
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

    cnn_model = SmallCNN()
    cnn_model.load_state_dict(torch.load(MODELS_DIR / "cnn_model.pth", map_location=device, weights_only=False))
    cnn_model.eval()

    cnn_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # ResNet model
    resnet_model = resnet18(weights=None)
    resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 1)
    resnet_model.load_state_dict(torch.load(MODELS_DIR / "resnet_resampled.pth", map_location=device, weights_only=False))
    resnet_model.eval()

    resnet_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Get predictions
    cnn_probs = []
    resnet_probs = []

    with torch.no_grad():
        for _, row in test_df.iterrows():
            # CNN prediction
            img = Image.open(row["full_path"]).convert("L")
            tensor = cnn_transform(img).unsqueeze(0)
            prob_cnn = torch.sigmoid(cnn_model(tensor).squeeze()).item()
            cnn_probs.append(prob_cnn)

            # ResNet prediction
            img = Image.open(row["full_path"]).convert("RGB")
            tensor = resnet_transform(img).unsqueeze(0)
            prob_resnet = torch.sigmoid(resnet_model(tensor).squeeze()).item()
            resnet_probs.append(prob_resnet)

    y_true = test_df["y_true"].values

    return {
        "CNN": (np.array(cnn_probs), y_true),
        "ResNet": (np.array(resnet_probs), y_true),
    }

# ─────────────────────────────────────────────
# CREATE COMPARISON PLOTS
# ─────────────────────────────────────────────
def create_comparison_plots(all_predictions):
    """Create ROC and PRC plots for all models."""

    # ROC plot
    plt.figure(figsize=(14, 8))
    for name, (y_pred_prob, y_true) in all_predictions.items():
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_val:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Chance', alpha=0.7)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve Comparison - All Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'roc_comparison_all.png', dpi=150, bbox_inches='tight')
    plt.close()

    # PRC plot
    plt.figure(figsize=(14, 8))
    for name, (y_pred_prob, y_true) in all_predictions.items():
        precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
        ap_score = average_precision_score(y_true, y_pred_prob)
        plt.plot(recall, precision, label=f'{name} (AP = {ap_score:.3f})', linewidth=2)

    # Baseline (no-skill line) - use pneumonia rate from first model
    _, first_y_true = next(iter(all_predictions.values()))
    positive_rate = np.mean(first_y_true)
    plt.hlines(positive_rate, 0, 1, linestyles='dashed', label='Chance', alpha=0.7, color='black')

    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve Comparison - All Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'prc_comparison_all.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved combined plots to {OUTPUT_DIR}")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  MODEL COMPARISON — ALL 6 MODELS")
    print("=" * 60)

    # Load data
    test_df, X_test_pca, y_test_pca, X_test_int, y_test_int = load_test_data()

    # Get predictions
    classical_preds = get_classical_predictions(X_test_pca, y_test_pca, X_test_int, y_test_int)
    neural_preds = get_neural_predictions(test_df)

    # Combine all predictions
    all_predictions = {**classical_preds, **neural_preds}

    # Create plots
    create_comparison_plots(all_predictions)

    print("\nModel performance summary:")
    for name, (y_pred_prob, y_true) in all_predictions.items():
        roc_auc_val = auc(*roc_curve(y_true, y_pred_prob)[:2])
        ap_score = average_precision_score(y_true, y_pred_prob)
        print("15")

    print(f"\n{'='*60}")
    print("  COMPLETED — Combined plots saved to reports/figures/")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()