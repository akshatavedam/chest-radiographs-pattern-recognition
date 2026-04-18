"""
error_analysis.py
------------------
Finds the INTERSECTION of errors across all 4 models:
  - FP: Normal images ALL 4 models predict as Pneumonia
  - FN: Pneumonia images ALL 4 models predict as Normal

Then picks up to 5 from each, shows the raw X-ray images,
and prints metadata to help explain why they're hard cases.

MODEL FILES (put all in cs3244_project root or update paths below):
  svm_hogpca_model.joblib     — SVC, expects 313 HOG+PCA features
  rf_hogpca_model.joblib      — RandomForest, expects 313 HOG+PCA features
  cnn_model.pth               — SmallCNN state dict, grayscale 224x224
  resnet_resampled.pth        — ResNet18 state dict, RGB 224x224

SVM/RF use pre-saved PCA features from data/processed_pca_features/
(X_test_pca.npy and y_test.npy) — these must be from the same split
as test_no_resample.csv.

HOW TO RUN:
    python error_analysis.py
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════
# SETTINGS — update paths if needed
# ═══════════════════════════════════════════════════════
PROJECT_ROOT = Path(".")

TEST_CSV   = PROJECT_ROOT / "data/metadata/split_before_patient_aware/test_no_resample.csv"
IMAGES_DIR = PROJECT_ROOT / "data/image_data/images_224"

# SVM + RF use pre-saved HOG+PCA features (313 components)
# These were saved by baselinemodels.ipynb to data/processed_pca_features/
PCA_FEATURES_DIR = PROJECT_ROOT / "data/processed_pca_features"

SVM_PATH    = PROJECT_ROOT / "reports/models/svm_hogpca_model.joblib"
RF_PATH     = PROJECT_ROOT / "reports/models/rf_hogpca_model.joblib"
CNN_PATH    = PROJECT_ROOT / "reports/models/cnn_model.pth"
RESNET_PATH = PROJECT_ROOT / "reports/models/resnet_resampled.pth"

OUTPUT_DIR  = PROJECT_ROOT / "reports/error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_EXAMPLES = 5
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
# LOAD TEST CSV
# ───────────────────────────────────────────────────────
def load_test_df():
    print("Loading test CSV...")
    df = pd.read_csv(TEST_CSV)
    df["full_path"] = df["new_image_id"].apply(lambda x: str(IMAGES_DIR / x))
    df = df[df["full_path"].apply(os.path.exists)].reset_index(drop=True)
    df["y_true"] = (df["label"].str.lower() == "pneumonia").astype(int)
    print(f"  {len(df)} images | Normal: {(df['y_true']==0).sum()}, Pneumonia: {(df['y_true']==1).sum()}")
    return df


# ───────────────────────────────────────────────────────
# SVM + RF PREDICTIONS
# Load pre-saved X_test_pca.npy (313 features) directly.
# These are already scaled+PCA-transformed by baselinemodels.ipynb.
# ───────────────────────────────────────────────────────
def predict_svm_rf(test_df):
    import joblib

    print("\n[SVM + RF] Loading pre-saved HOG+PCA features...")
    x_path = PCA_FEATURES_DIR / "X_test_pca.npy"
    y_path = PCA_FEATURES_DIR / "y_test.npy"

    if not x_path.exists() or not y_path.exists():
        print(f"  ERROR: PCA feature files not found in {PCA_FEATURES_DIR}")
        print("  These should have been saved by baselinemodels.ipynb.")
        return None, None

    X_test_pca = np.load(x_path)
    y_test_npy = np.load(y_path)
    y_true     = test_df["y_true"].values

    print(f"  X_test_pca shape: {X_test_pca.shape}  (expecting n×313)")

    # Verify alignment with test CSV
    if len(y_test_npy) != len(y_true):
        print(f"  WARNING: y_test.npy has {len(y_test_npy)} rows, test CSV has {len(y_true)}.")
        print("  They may not align — check both come from test_no_resample.csv.")
    elif np.array_equal(y_test_npy.astype(int), y_true):
        print("  ✓ y_test.npy aligns with test CSV labels")
    else:
        print("  WARNING: y_test.npy labels don't match test CSV — check splits are the same.")

    svm = joblib.load(SVM_PATH)
    rf  = joblib.load(RF_PATH)
    print(f"  SVM loaded: {type(svm).__name__}, expects {svm.n_features_in_} features")
    print(f"  RF  loaded: {type(rf).__name__},  expects {rf.n_features_in_} features")

    svm_preds = svm.predict(X_test_pca).astype(int)
    rf_preds  = rf.predict(X_test_pca).astype(int)

    print(f"  SVM: {svm_preds.sum()} predicted Pneumonia, {(svm_preds==0).sum()} Normal")
    print(f"  RF:  {rf_preds.sum()} predicted Pneumonia, {(rf_preds==0).sum()} Normal")
    return svm_preds, rf_preds


# ───────────────────────────────────────────────────────
# CNN PREDICTIONS
# Architecture confirmed from state dict:
#   block1: Conv(1→32), BN, ReLU, MaxPool
#   block2: Conv(32→64), BN, ReLU, MaxPool
#   block3: Conv(64→128), BN, ReLU, MaxPool
#   classifier: Flatten → Linear(100352→128) → ReLU → Dropout → Linear(128→1)
# Grayscale input, Normalize(0.5, 0.5)
# ───────────────────────────────────────────────────────
def predict_cnn(test_df):
    import torch
    import torch.nn as nn
    import torchvision.transforms as T

    print(f"\n[CNN] Loading from {CNN_PATH} ...")

    device = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))
    print(f"  Device: {device}")

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
                nn.ReLU(), nn.MaxPool2d(2))
            self.block2 = nn.Sequential(
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
                nn.ReLU(), nn.MaxPool2d(2))
            self.block3 = nn.Sequential(
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
                nn.ReLU(), nn.MaxPool2d(2))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 28 * 28, 128), nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1))
        def forward(self, x):
            return self.classifier(self.block3(self.block2(self.block1(x))))

    model = SmallCNN()
    model.load_state_dict(
        torch.load(CNN_PATH, map_location="cpu", weights_only=False))
    model.to(device)
    model.eval()
    print("  Loaded.")

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5]),
    ])

    probs, preds = [], []
    with torch.no_grad():
        for _, row in test_df.iterrows():
            img    = Image.open(row["full_path"]).convert("L")
            tensor = transform(img).unsqueeze(0).to(device)
            prob   = torch.sigmoid(model(tensor).squeeze()).item()
            probs.append(prob)
            preds.append(1 if prob >= 0.5 else 0)

    preds = np.array(preds)
    print(f"  CNN: {preds.sum()} predicted Pneumonia, {(preds==0).sum()} Normal")
    return preds, np.array(probs)


# ───────────────────────────────────────────────────────
# RESNET PREDICTIONS
# Architecture confirmed: ResNet18, fc replaced with Linear(512→1)
# RGB input, 224×224, no normalization (matched to Resnet_resampled.ipynb)
# ───────────────────────────────────────────────────────
def predict_resnet(test_df):
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    import torchvision.models as models

    print(f"\n[ResNet18] Loading from {RESNET_PATH} ...")

    device = (torch.device("mps")  if torch.backends.mps.is_available() else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("cpu"))
    print(f"  Device: {device}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(
        torch.load(RESNET_PATH, map_location="cpu", weights_only=False))
    model.to(device)
    model.eval()
    print("  Loaded.")

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])

    probs, preds = [], []
    with torch.no_grad():
        for _, row in test_df.iterrows():
            img    = Image.open(row["full_path"]).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            prob   = torch.sigmoid(model(tensor).squeeze()).item()
            probs.append(prob)
            preds.append(1 if prob >= 0.5 else 0)

    preds = np.array(preds)
    print(f"  ResNet: {preds.sum()} predicted Pneumonia, {(preds==0).sum()} Normal")
    return preds, np.array(probs)


# ───────────────────────────────────────────────────────
# FIND INTERSECTION FP AND FN
# ───────────────────────────────────────────────────────
def find_intersections(test_df, svm_preds, rf_preds, cnn_preds, resnet_preds):
    y_true = test_df["y_true"].values

    # FP: truth=Normal(0), ALL models predict Pneumonia(1)
    fp_mask = ((svm_preds == 1) & (rf_preds == 1) &
               (cnn_preds == 1) & (resnet_preds == 1) & (y_true == 0))

    # FN: truth=Pneumonia(1), ALL models predict Normal(0)
    fn_mask = ((svm_preds == 0) & (rf_preds == 0) &
               (cnn_preds == 0) & (resnet_preds == 0) & (y_true == 1))

    fp_indices = np.where(fp_mask)[0]
    fn_indices = np.where(fn_mask)[0]

    print(f"\n{'═'*60}")
    print("  ERROR INTERSECTION SUMMARY")
    print(f"{'═'*60}")
    print(f"\nFP (Normal → all 4 predict Pneumonia): {len(fp_indices)} images")
    print(f"FN (Pneumonia → all 4 predict Normal):  {len(fn_indices)} images")

    # Per-model error counts
    print("\nPer-model error counts on full test set:")
    print(f"  {'Model':<10} {'FP':>6}  {'FN':>6}  {'Total Errors':>12}")
    print("  " + "─" * 36)
    model_preds = [("SVM", svm_preds), ("RF", rf_preds),
                   ("CNN", cnn_preds), ("ResNet", resnet_preds)]
    for name, preds in model_preds:
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        total_errors = fp + fn
        print(f"  {name:<10} {fp:>6}  {fn:>6}  {total_errors:>12}")

    return fp_indices, fn_indices


def analyze_pairwise_overlaps(test_df, svm_preds, rf_preds, cnn_preds, resnet_preds):
    """Analyze which pairs of models make the same errors."""
    y_true = test_df["y_true"].values
    model_preds = {
        "SVM": svm_preds,
        "RF": rf_preds,
        "CNN": cnn_preds,
        "ResNet": resnet_preds
    }
    
    print(f"\n{'═'*60}")
    print("  PAIRWISE ERROR OVERLAP ANALYSIS")
    print(f"{'═'*60}")
    
    # FP overlaps (all predicting pneumonia when truth is normal)
    print("\nFalse Positive overlaps (Normal images misclassified as Pneumonia):")
    fp_by_model = {}
    for name, preds in model_preds.items():
        fp_by_model[name] = (preds == 1) & (y_true == 0)
    
    for i, model1 in enumerate(model_preds.keys()):
        for j, model2 in enumerate(model_preds.keys()):
            if i < j:
                overlap = (fp_by_model[model1] & fp_by_model[model2]).sum()
                total_fp1 = fp_by_model[model1].sum()
                total_fp2 = fp_by_model[model2].sum()
                print(f"  {model1}∩{model2} FP: {overlap:>3} "
                      f"({overlap/max(total_fp1,1)*100:>5.1f}% of {model1} FPs, "
                      f"{overlap/max(total_fp2,1)*100:>5.1f}% of {model2} FPs)")
    
    # FN overlaps (all predicting normal when truth is pneumonia)
    print("\nFalse Negative overlaps (Pneumonia images misclassified as Normal):")
    fn_by_model = {}
    for name, preds in model_preds.items():
        fn_by_model[name] = (preds == 0) & (y_true == 1)
    
    for i, model1 in enumerate(model_preds.keys()):
        for j, model2 in enumerate(model_preds.keys()):
            if i < j:
                overlap = (fn_by_model[model1] & fn_by_model[model2]).sum()
                total_fn1 = fn_by_model[model1].sum()
                total_fn2 = fn_by_model[model2].sum()
                print(f"  {model1}∩{model2} FN: {overlap:>3} "
                      f"({overlap/max(total_fn1,1)*100:>5.1f}% of {model1} FNs, "
                      f"{overlap/max(total_fn2,1)*100:>5.1f}% of {model2} FNs)")


def analyze_errors_by_metadata(test_df, svm_preds, rf_preds, cnn_preds, resnet_preds):
    """Break down error rates by view type and source dataset."""
    y_true = test_df["y_true"].values
    model_preds = {
        "SVM": svm_preds,
        "RF": rf_preds,
        "CNN": cnn_preds,
        "ResNet": resnet_preds
    }
    
    print(f"\n{'═'*60}")
    print("  ERROR ANALYSIS BY METADATA")
    print(f"{'═'*60}")
    
    # By view type
    if "view" in test_df.columns:
        print("\nError rates by view type:")
        print(f"  {'View':<6} {'Model':<8} {'FP Rate':>8} {'FN Rate':>8} {'Total':>6}")
        print("  " + "─" * 38)
        
        for view in sorted(test_df["view"].dropna().unique()):
            view_mask = test_df["view"] == view
            view_total = view_mask.sum()
            view_pneumonia = (y_true[view_mask] == 1).sum()
            view_normal = (y_true[view_mask] == 0).sum()
            
            for model_name, preds in model_preds.items():
                fp = ((preds[view_mask] == 1) & (y_true[view_mask] == 0)).sum()
                fn = ((preds[view_mask] == 0) & (y_true[view_mask] == 1)).sum()
                fp_rate = fp / max(view_normal, 1) * 100
                fn_rate = fn / max(view_pneumonia, 1) * 100
                print(f"  {view:<6} {model_name:<8} {fp_rate:>8.1f}% {fn_rate:>8.1f}% {fp+fn:>6}")
    
    # By source dataset
    if "source_dataset" in test_df.columns:
        print("\nError rates by source dataset:")
        print(f"  {'Dataset':<12} {'Model':<8} {'FP Rate':>8} {'FN Rate':>8} {'Total':>6}")
        print("  " + "─" * 46)
        
        for dataset in sorted(test_df["source_dataset"].dropna().unique()):
            ds_mask = test_df["source_dataset"] == dataset
            ds_total = ds_mask.sum()
            ds_pneumonia = (y_true[ds_mask] == 1).sum()
            ds_normal = (y_true[ds_mask] == 0).sum()
            
            for model_name, preds in model_preds.items():
                fp = ((preds[ds_mask] == 1) & (y_true[ds_mask] == 0)).sum()
                fn = ((preds[ds_mask] == 0) & (y_true[ds_mask] == 1)).sum()
                fp_rate = fp / max(ds_normal, 1) * 100
                fn_rate = fn / max(ds_pneumonia, 1) * 100
                print(f"  {dataset:<12} {model_name:<8} {fp_rate:>8.1f}% {fn_rate:>8.1f}% {fp+fn:>6}")


# ───────────────────────────────────────────────────────
# VISUALISE + PRINT METADATA
# ───────────────────────────────────────────────────────
def analyse_and_plot(test_df, indices, error_type,
                     cnn_probs, resnet_probs,
                     svm_preds, rf_preds, cnn_preds, resnet_preds,
                     n=5):
    if len(indices) == 0:
        print(f"\nNo intersection {error_type} images found.")
        print("  This is actually good — no single image fools all 4 models simultaneously.")
        return

    chosen = indices[:n]
    subset = test_df.iloc[chosen].reset_index(drop=True)

    label_str = ("Normal scans ALL models called Pneumonia"
                 if error_type == "FP"
                 else "Pneumonia scans ALL models called Normal")

    print(f"\n{'═'*60}")
    print(f"  {error_type} EXAMPLES: {label_str}")
    print(f"  ({len(chosen)} shown out of {len(indices)} total)")
    print(f"{'═'*60}\n")

    # Print metadata + per-model predictions for each image
    for i, (idx, row) in enumerate(zip(chosen, subset.itertuples())):
        print(f"Image {i+1}: {row.new_image_id}")
        meta_fields = ["source_dataset", "view", "age", "sex", "label"]
        for col in meta_fields:
            if col in test_df.columns:
                print(f"  {col:<18}: {getattr(row, col, 'N/A')}")
        print(f"  {'True label':<18}: {'Normal' if test_df.iloc[idx]['y_true']==0 else 'Pneumonia'}")
        print(f"  SVM pred         : {'Pneumonia' if svm_preds[idx]==1 else 'Normal'}")
        print(f"  RF  pred         : {'Pneumonia' if rf_preds[idx]==1 else 'Normal'}")
        print(f"  CNN pred (prob)  : {'Pneumonia' if cnn_preds[idx]==1 else 'Normal'} ({cnn_probs[idx]:.3f})")
        print(f"  ResNet pred(prob): {'Pneumonia' if resnet_preds[idx]==1 else 'Normal'} ({resnet_probs[idx]:.3f})")
        print()

    # Plot images
    ncols = len(chosen)
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    for ax, (idx, (_, row)) in zip(axes, zip(chosen, subset.iterrows())):
        img = Image.open(row["full_path"]).convert("L")
        ax.imshow(img, cmap="gray")

        lines = [row["new_image_id"]]
        for col in ["source_dataset", "view", "age", "sex"]:
            if col in row and pd.notna(row[col]):
                lines.append(f"{col}: {row[col]}")
        lines.append(f"True: {'Normal' if test_df.iloc[idx]['y_true']==0 else 'Pneumonia'}")
        lines.append(f"CNN:    {cnn_probs[idx]:.2f}  ResNet: {resnet_probs[idx]:.2f}")

        ax.set_title("\n".join(lines), fontsize=6.5, loc="center")
        ax.axis("off")

    colour = "#d62728" if error_type == "FP" else "#1f77b4"
    fig.suptitle(f"Intersection {error_type}: {label_str}",
                 fontsize=11, fontweight="bold", color=colour)
    plt.tight_layout()

    save_path = OUTPUT_DIR / f"intersection_{error_type.lower()}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Image grid saved: {save_path}")


def print_pattern_summary(test_df, fp_indices, fn_indices):
    print(f"\n{'═'*60}")
    print("  PATTERN ANALYSIS")
    print(f"{'═'*60}")
    print("Look for common traits that might explain why these images fool all models.\n")

    for error_type, indices in [("FP (Normal→Pneumonia)", fp_indices),
                                 ("FN (Pneumonia→Normal)", fn_indices)]:
        if len(indices) == 0:
            continue
        subset = test_df.iloc[indices]
        print(f"--- {error_type} ({len(indices)} images) ---")
        for col in ["source_dataset", "view", "sex"]:
            if col in subset.columns:
                vc = subset[col].value_counts()
                print(f"  {col}: {vc.to_dict()}")
        if "age" in subset.columns:
            ages = subset["age"].dropna()
            if len(ages) > 0:
                print(f"  age:  mean={ages.mean():.1f}, min={ages.min():.0f}, max={ages.max():.0f}")
        print()


# ───────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ERROR ANALYSIS — INTERSECTION FP & FN ACROSS 4 MODELS")
    print("=" * 60)

    test_df = load_test_df()

    svm_preds, rf_preds = predict_svm_rf(test_df)
    if svm_preds is None:
        return

    cnn_preds,    cnn_probs    = predict_cnn(test_df)
    resnet_preds, resnet_probs = predict_resnet(test_df)

    fp_indices, fn_indices = find_intersections(
        test_df, svm_preds, rf_preds, cnn_preds, resnet_preds)

    # Add pairwise overlap analysis
    analyze_pairwise_overlaps(test_df, svm_preds, rf_preds, cnn_preds, resnet_preds)
    
    # Add metadata-based error analysis
    analyze_errors_by_metadata(test_df, svm_preds, rf_preds, cnn_preds, resnet_preds)

    analyse_and_plot(test_df, fp_indices, "FP",
                     cnn_probs, resnet_probs,
                     svm_preds, rf_preds, cnn_preds, resnet_preds,
                     n=N_EXAMPLES)

    analyse_and_plot(test_df, fn_indices, "FN",
                     cnn_probs, resnet_probs,
                     svm_preds, rf_preds, cnn_preds, resnet_preds,
                     n=N_EXAMPLES)

    print_pattern_summary(test_df, fp_indices, fn_indices)

    print(f"\n{'='*60}")
    print(f"  DONE. Plots saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
