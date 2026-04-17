"""
step2_logreg.py
----------------
Trains Logistic Regression on split_before_patient_aware train/val/test metadata
and evaluates on split_before_patient_aware test.csv.

HOW TO RUN:
    python step2_logreg.py

REQUIRES:
    histogram_features.csv  (run step1 first!)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
FEATURES_CSV = "./data/processed_intensity_histogram/histogram_features.csv"
TRAIN_CSV    = "./data/metadata/split_before_patient_aware/train_patient_aware_2to1.csv"
TEST_CSV     = "./data/metadata/split_before_patient_aware/test_no_resample.csv"
RANDOM_STATE = 42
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


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["Normal", "Pneumonia"]))

    cm = confusion_matrix(y_test, y_pred, labels=["Normal", "Pneumonia"])
    print("Confusion Matrix:")
    print(f"                 Predicted Normal  Predicted Pneumonia")
    print(f"  Actual Normal      {cm[0,0]:<18} {cm[0,1]}")
    print(f"  Actual Pneumonia   {cm[1,0]:<18} {cm[1,1]}")

    auc = roc_auc_score((y_test == "Pneumonia").astype(int), y_prob)
    print(f"\nAUC-ROC Score: {auc:.4f}")
    print("  (1.0 = perfect, 0.5 = random guessing)")

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"Sensitivity (caught pneumonia cases): {sensitivity:.1%}")
    print(f"Specificity (correctly cleared normal): {specificity:.1%}")


def main():
    print("=" * 55)
    print("  STEP 2: LOGISTIC REGRESSION (no PCA)")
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

    print("\nTraining Logistic Regression...")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_scaled, y_train)
    print("  Training complete.")

    print(f"\n{'─'*55}")
    print("  RESULTS: Logistic Regression (32 histogram bins)")
    print(f"{'─'*55}\n")
    evaluate(model, X_test_scaled, y_test)

    print("\n─── What the model learned ───────────────────────────")
    coefs = model.coef_[0]
    n = len(coefs)
    print("Top 5 bins most predictive of PNEUMONIA:")
    for i in np.argsort(coefs)[-5:][::-1]:
        lo, hi = i*(255/n), (i+1)*(255/n)
        print(f"  bin_{i} (brightness ~{lo:.0f}–{hi:.0f}): weight={coefs[i]:.3f}")

    print("\nTop 5 bins most predictive of NORMAL:")
    for i in np.argsort(coefs)[:5]:
        lo, hi = i*(255/n), (i+1)*(255/n)
        print(f"  bin_{i} (brightness ~{lo:.0f}–{hi:.0f}): weight={coefs[i]:.3f}")

    print("\n✅ Done. Share AUC-ROC with your team.")


if __name__ == "__main__":
    main()
