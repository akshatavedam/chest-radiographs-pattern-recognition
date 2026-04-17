"""
step3_pca_logreg.py
--------------------
Trains PCA + Logistic Regression on split_before_patient_aware train/val/test metadata
and evaluates on split_before_patient_aware test.csv.

HOW TO RUN:
    python step3_pca_logreg.py

REQUIRES:
    histogram_features.csv  (run step1 first!)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model  import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline      import Pipeline
from sklearn.metrics       import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
FEATURES_CSV    = "./data/processed_intensity_histogram/histogram_features.csv"
TRAIN_CSV       = "./data/metadata/split_before_patient_aware/train_patient_aware_2to1.csv"
TEST_CSV        = "./data/metadata/split_before_patient_aware/test_no_resample.csv"
RANDOM_STATE    = 42
VARIANCE_TARGET = 0.95
# ─────────────────────────────────────────────


def load_split(features_df, metadata_csv, split_name):
    print(f"  Loading {split_name} from {metadata_csv} ...")
    meta = pd.read_csv(metadata_csv)
    print(f"    {len(meta)} images listed")

    merged = meta.merge(features_df, left_on="new_image_id", right_on="image_id", how="inner")

    missing = len(meta) - len(merged)
    if missing > 0:
        print(f"    Warning: {missing} images not found in histogram_features.csv")
        print(f"    → Did you re-run step1 after adding test.csv support?")

    feature_cols = [c for c in features_df.columns if c.startswith("bin_")]
    X = merged[feature_cols].values
    y = merged["label_x"].values

    print(f"    {X.shape[0]} usable images, {X.shape[1]} features each")
    print(f"    Label breakdown: {dict(zip(*np.unique(y, return_counts=True)))}")
    return X, y


def evaluate(model_or_pipeline, X_test, y_test):
    y_pred = model_or_pipeline.predict(X_test)
    y_prob = model_or_pipeline.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["Normal", "Pneumonia"]))

    cm = confusion_matrix(y_test, y_pred, labels=["Normal", "Pneumonia"])
    print("Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Pneumonia")
    print(f"  Actual Normal      {cm[0,0]:<18} {cm[0,1]}")
    print(f"  Actual Pneumonia   {cm[1,0]:<18} {cm[1,1]}")

    auc = roc_auc_score((y_test == "Pneumonia").astype(int), y_prob)
    print(f"\nAUC-ROC Score: {auc:.4f}")

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"Sensitivity (caught pneumonia cases): {sensitivity:.1%}")
    print(f"Specificity (correctly cleared normal): {specificity:.1%}")
    return auc


def plot_pca_variance(pca, save_path="pca_variance.png"):
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(cumvar)+1), cumvar, marker="o", color="steelblue")
    plt.axhline(y=0.95, color="red", linestyle="--", label="95% variance")
    plt.xlabel("Number of PCA Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA: How many components do we need?")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"PCA variance plot saved → {save_path}")


def main():
    print("=" * 55)
    print("  STEP 3: PCA + LOGISTIC REGRESSION")
    print("=" * 55)

    print(f"\nLoading features from {FEATURES_CSV} ...")
    features_df = pd.read_csv(FEATURES_CSV)
    print(f"  {len(features_df)} total images in feature bank")

    print()
    X_train, y_train = load_split(features_df, TRAIN_CSV, "TRAIN")
    print()
    X_test,  y_test  = load_split(features_df, TEST_CSV,  "TEST")

    if len(X_test) == 0:
        print("\nERROR: No test images found in feature bank.")
        print("  → Please re-run step1 first (it now processes test images too).")
        exit(1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"\nRunning PCA on {X_train.shape[1]} features...")
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_train_scaled)
    plot_pca_variance(pca_full)

    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, VARIANCE_TARGET)) + 1
    print(f"{n_components} components explain ≥{VARIANCE_TARGET*100:.0f}% of variance")
    print(f"(Down from {X_train.shape[1]} original features → {X_train.shape[1] - n_components} dropped)")

    print(f"\nTraining PCA({n_components} components) + Logistic Regression...")
    pipeline = Pipeline([
        ("pca",    PCA(n_components=n_components, random_state=RANDOM_STATE)),
        ("logreg", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])
    pipeline.fit(X_train_scaled, y_train)
    print("  Training complete.")

    print(f"\n{'─'*55}")
    print(f"  RESULTS: PCA ({n_components} components) + Logistic Regression")
    print(f"{'─'*55}\n")
    auc = evaluate(pipeline, X_test_scaled, y_test)

    pca_fitted = pipeline.named_steps["pca"]
    print("\n─── PCA Component Breakdown ──────────────────────────")
    print(f"{'Component':<12} {'Variance Explained':>20} {'Cumulative':>12}")
    print("─" * 46)
    cumulative = 0
    for i, var in enumerate(pca_fitted.explained_variance_ratio_):
        cumulative += var
        print(f"  PC{i+1:<9} {var*100:>18.1f}%  {cumulative*100:>10.1f}%")

    print("\n─── Summary ──────────────────────────────────────────")
    print(f"Original features:  {X_train.shape[1]}")
    print(f"After PCA:          {n_components} components")
    print(f"Variance retained:  {pca_fitted.explained_variance_ratio_.sum()*100:.1f}%")
    print(f"AUC-ROC:            {auc:.4f}")
    print("\n Done. Compare this AUC to step2's AUC to see if PCA helped.")


if __name__ == "__main__":
    main()
