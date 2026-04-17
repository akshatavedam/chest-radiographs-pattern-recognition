"""
step1_extract_features.py
--------------------------
Reads ALL images (from train.csv AND test.csv) and extracts
intensity histogram features. Saves everything to histogram_features.csv.

We need BOTH because step2 and step3 will use test.csv images for
evaluation — if we only process train images, the test images won't
be in the feature bank.

HOW TO RUN:
    python step1_extract_features.py

OUTPUT:
    histogram_features.csv
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
TRAIN_CSV  = "./data/metadata/split_before_patient_aware/train_patient_aware_2to1.csv"
TEST_CSV   = "./data/metadata/split_before_patient_aware/test_no_resample.csv"
VAL_CSV    = "./data/metadata/split_before_patient_aware/val_no_resample.csv"
IMAGES_DIR = "./data/image_data/images_224"
NUM_BINS   = 32
OUTPUT_CSV = "./data/metadata/processed_intensity_histogram/histogram_features.csv"
# ─────────────────────────────────────────────


def load_grayscale(path):
    if not os.path.exists(path):
        return None
    try:
        return np.array(Image.open(path).convert("L"))
    except Exception as e:
        print(f"  Warning: could not open {path}: {e}")
        return None


def histogram_features(img_array, num_bins=32):
    counts, _ = np.histogram(img_array.flatten(), bins=num_bins, range=(0, 255))
    return counts / img_array.size


def main():
    print("=" * 55)
    print("  STEP 1: EXTRACT INTENSITY HISTOGRAM FEATURES")
    print("=" * 55)

    # ── Sanity checks ──────────────────────────────────────
    for path, label in [
    (TRAIN_CSV, "train.csv"),
    (TEST_CSV, "test.csv"),
    (VAL_CSV, "val.csv"),   # 👈 ADD
    (IMAGES_DIR, "Images folder")
    ]:
        if not os.path.exists(path):
            print(f"\nERROR: {label} not found at '{path}'")
            print("  Make sure you're running from the repo root folder.")
            exit(1)

    # ── Load both CSVs and combine ─────────────────────────
    print(f"\nLoading metadata CSVs...")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    val_df = pd.read_csv(VAL_CSV)

    print(f"  train.csv:   {len(train_df)} images")
    print(f"  val.csv:     {len(val_df)} images")
    print(f"  test.csv:    {len(test_df)} images")

    # Combine — we just need the image filenames and labels
    # Keep only the columns we need, then stack
    cols_needed = ["new_image_id", "label"]
    all_df = pd.concat([
        train_df[cols_needed],
        val_df[cols_needed],
        test_df[cols_needed]
    ], ignore_index=True)

    # Drop duplicates in case any image appears in both CSVs
    all_df = all_df.drop_duplicates(subset="new_image_id")
    print(f"  Combined (deduplicated): {len(all_df)} unique images")

    # ── Extract features ───────────────────────────────────
    print(f"\nExtracting {NUM_BINS}-bin histograms from all images...")
    print(f"Looking in: {IMAGES_DIR}\n")

    rows = []
    skipped = 0

    for _, row in tqdm(all_df.iterrows(), total=len(all_df)):
        img_path = os.path.join(IMAGES_DIR, row["new_image_id"])
        img      = load_grayscale(img_path)

        if img is None:
            skipped += 1
            continue

        hist = histogram_features(img, NUM_BINS)

        entry = {"image_id": row["new_image_id"], "label": row["label"]}
        for i, v in enumerate(hist):
            entry[f"bin_{i}"] = v
        rows.append(entry)

    # ── Save ───────────────────────────────────────────────
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False)

    print(f"\nDone! Processed {len(rows)} images, skipped {skipped}.")
    print(f"Saved to: {OUTPUT_CSV}")
    print(f"Shape: {out.shape}  ({out.shape[0]} images × {out.shape[1]} columns)")
    print("\n Ready for step2 and step3.")


if __name__ == "__main__":
    main()
