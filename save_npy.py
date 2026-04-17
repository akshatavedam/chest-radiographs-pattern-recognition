"""
save_npy.py
------------
Saves histogram features as 4 separate .npy files:
  - X_train.npy  shape: (n_train, 32)  — feature matrix for training
  - y_train.npy  shape: (n_train,)     — labels for training
  - X_test.npy   shape: (n_test, 32)   — feature matrix for testing
  - y_test.npy   shape: (n_test,)      — labels for testing

Label encoding: Normal = 0, Pneumonia = 1

HOW TO RUN:
    python save_npy.py

REQUIRES:
    histogram_features.csv  (run step1 first!)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
FEATURES_CSV = "./histogram_features.csv"
TRAIN_CSV    = "./data/metadata/split_before_patient_aware/train_no_resample.csv"
TEST_CSV     = "./data/metadata/split_before_patient_aware/test_no_resample.csv"
VAL_CSV      = "./data/metadata/split_before_patient_aware/val_no_resample.csv"
# ─────────────────────────────────────────────

LABEL_MAP = {"Normal": 0, "Pneumonia": 1}


def load_split(features_df, metadata_csv, split_name):
    print(f"Loading {split_name}...")
    meta   = pd.read_csv(metadata_csv)
    merged = meta.merge(features_df, left_on="new_image_id", right_on="image_id", how="inner")
    missing = len(meta) - len(merged)
    if missing > 0:
        print(f"  Warning: {missing} images not found in histogram_features.csv")
    feature_cols = [c for c in features_df.columns if c.startswith("bin_")]
    X = merged[feature_cols].values
    y = merged["label_x"].map(LABEL_MAP).values
    print(f"  {X.shape[0]} images | Normal: {(y==0).sum()} | Pneumonia: {(y==1).sum()}")
    return X, y


def main():
    print("=" * 50)
    print("  SAVING FEATURES AS 4 .NPY FILES")
    print("=" * 50)
    print()

    features_df = pd.read_csv(FEATURES_CSV)
    print(f"Feature bank: {len(features_df)} images\n")

    X_train, y_train = load_split(features_df, TRAIN_CSV, "TRAIN")
    X_val,   y_val   = load_split(features_df, VAL_CSV,   "VAL")
    X_test,  y_test  = load_split(features_df, TEST_CSV,  "TEST")

    # Scale (fit on train only, apply same scale to test)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # Save as 4 separate files
    np.save("X_train.npy", X_train)
    np.save("y_train.npy", y_train)

    np.save("X_val.npy", X_val)
    np.save("y_val.npy", y_val)

    np.save("X_test.npy",  X_test)
    np.save("y_test.npy",  y_test)

    print("\nSaved 4 files:")
    print(f"  X_train.npy  shape: {X_train.shape}  (features)")
    print(f"  y_train.npy  shape: {y_train.shape}   (labels: 0=Normal, 1=Pneumonia)")
    print(f"  X_val.npy    shape: {X_val.shape}")
    print(f"  y_val.npy    shape: {y_val.shape}")
    print(f"  X_test.npy   shape: {X_test.shape}   (features)")
    print(f"  y_test.npy   shape: {y_test.shape}    (labels: 0=Normal, 1=Pneumonia)")
    print()
    print("Tell your friend to load like this:")
    print("  import numpy as np")
    print("  X_train = np.load('X_train.npy')")
    print("  y_train = np.load('y_train.npy')")
    
    
    print("  X_test  = np.load('X_test.npy')")
    print("  y_test  = np.load('y_test.npy')")
    print()
    print("✅ Done.")


if __name__ == "__main__":
    main()
