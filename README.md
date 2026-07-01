# CS3244 Project Group 29 - Pattern Recognition of Respiratory Infections in Chest Radiographs

Binary chest X-ray classification comparing classical and deep learning pipelines. The project trains and evaluates six model variants on a combined dataset of ~28,000 X-ray images drawn from three sources (NIH, Kaggle, and a COVID-19 dataset), using patient-aware train/val/test splits to prevent data leakage.

## Project Overview

**Task:** Classify chest X-rays as Normal or Pneumonia.

**Models compared:**

| Category | Model |
|---|---|
| Classical | Intensity Histogram + SVM |
| Classical | Intensity Histogram + Random Forest |
| Classical | HOG + PCA + SVM |
| Classical | HOG + PCA + Random Forest |
| Deep Learning | Custom CNN |
| Deep Learning | Fine-tuned ResNet18 |

## Repository Layout

```
cs3244_project/
├── data/
│   ├── image_data/images_224/          # ~28k preprocessed 224×224 PNG X-rays (~676 MB)
│   ├── raw_image_data/                 # Original unprocessed images (~771 MB)
│   ├── metadata/split_before_patient_aware/  # Train/val/test CSVs
│   ├── processed_intensity_histogram/  # Histogram features (.csv and .npy)
│   ├── processed_pca_features/         # HOG+PCA features, resampled
│   ├── processed_pca_features_gridsearch/    # HOG+PCA features, GridSearch variant
│   └── processed_pca_features_unsampled/     # HOG+PCA features, no resampling
├── notebooks/
│   ├── 01_data_cleaning/               # Source-specific data cleaning (3 notebooks)
│   ├── 02_integration_eda/             # Dataset integration, preprocessing, EDA
│   ├── 03_splitting/                   # Train/val/test split strategies (5 notebooks)
│   ├── 04_features_extraction/         # HOG+PCA+LogReg experiments (3 variants)
│   ├── 05_classical_models/            # SVM and Random Forest training
│   ├── 06_neural_models/               # CNN and ResNet training + Grad-CAM
│   └── 07_bootstrap_evaluation/        # Bootstrap confidence intervals
├── reports/
│   ├── models/                         # 13 saved model files (.pth, .joblib, .pkl)
│   ├── figures/                        # EDA and distribution plots
│   ├── results/                        # Per-model metrics and training history
│   ├── error_analysis/                 # Visualizations of model failure cases
│   ├── gradcam_outputs_resnet/         # Grad-CAM output images
│   ├── model_comparison.py             # ROC/PRC comparison plots for all models
│   └── error_analysis/error_analysis.py  # Failure-mode analysis script
└── src/
    ├── step1_extract_features.py       # Extract 32-bin intensity histograms
    ├── step2_logreg.py                 # Logistic regression on histogram features
    ├── step3_pca_logreg.py             # PCA + logistic regression on histograms
    └── save_npy.py                     # Convert histogram CSV to .npy splits
```

## Setup

**Python version used during development: 3.11.4** (no other version has been tested).

```bash
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\Activate.ps1       # Windows PowerShell

pip install -r requirements.txt
```

> All scripts and notebooks use relative paths and must be run from the **repository root**.

## Pipeline Execution Order

The numbered notebook directories reflect the intended order. Stages 1–3 produced the data and features already committed to `data/`; you only need to re-run them if starting from the original raw sources.

### Stage 1 — Data cleaning (skip if `data/` is populated)

```
notebooks/01_data_cleaning/covid_cleaning.ipynb
notebooks/01_data_cleaning/kaggle_cleaning.ipynb
notebooks/01_data_cleaning/nih_cleaning.ipynb
```

### Stage 2 — Integration, preprocessing, EDA (skip if `data/` is populated)

```
notebooks/02_integration_eda/integrate_preprocess_eda.ipynb
```

Resizes all images to 224×224 and saves them to `data/image_data/images_224/`.

### Stage 3 — Train/val/test splitting (skip if `data/metadata/` is populated)

```
notebooks/03_splitting/patient_aware_sampling_method.ipynb  # primary split
notebooks/03_splitting/resample_source_aware.ipynb           # resampling (2:1 pneumonia:normal)
```

Patient-aware splitting ensures no patient's images appear in more than one split.

### Stage 4 — Feature extraction

**Option A — CLI scripts (intensity histogram pipeline):**

```bash
python src/step1_extract_features.py   # → data/processed_intensity_histogram/histogram_features.csv
python src/save_npy.py                 # → X_train.npy, y_train.npy, X_test.npy, y_test.npy
python src/step2_logreg.py             # train logistic regression on raw histograms
python src/step3_pca_logreg.py         # train PCA + logistic regression
```

**Option B — Notebooks (HOG + PCA pipeline):**

```
notebooks/04_features_extraction/HOG_PCA_Logreg.ipynb                      # primary
notebooks/04_features_extraction/HOG_PCA_Logreg_resample_GridSearch.ipynb   # with GridSearchCV
notebooks/04_features_extraction/HOG_PCA_Logreg_unsampled.ipynb             # no resampling
```

### Stage 5 — Classical models

```
notebooks/05_classical_models/baselinemodels.ipynb           # SVM and RF on HOG+PCA features
notebooks/05_classical_models/histogram_no_pca_svm_rf.ipynb  # SVM and RF on raw histogram features
```

Saved models go to `reports/models/`.

### Stage 6 — Neural models

```
notebooks/06_neural_models/cnn_train.ipynb          # train custom CNN (grayscale input)
notebooks/06_neural_models/Resnet_resampled.ipynb   # fine-tune ResNet18 (resampled data)
notebooks/06_neural_models/Resnet_unsampled.ipynb   # fine-tune ResNet18 (no resampling)
notebooks/06_neural_models/cnn_gradcam.ipynb        # Grad-CAM for CNN
notebooks/06_neural_models/resnet_gradcam.ipynb     # Grad-CAM for ResNet
notebooks/06_neural_models/resnet_evaluate_raw_subset.ipynb  # evaluate ResNet on raw images
```

CNN expects grayscale 224×224 input; ResNet expects RGB 224×224 input.

### Stage 7 — Evaluation and comparison

```bash
python reports/model_comparison.py                      # ROC + PRC curves for all 6 models
python reports/error_analysis/error_analysis.py         # failure-mode analysis
```

```
notebooks/07_bootstrap_evaluation/bootstrap_ci_evaluation.ipynb  # 95% CI via bootstrap
```

## Key Data Files

| File | Description |
|---|---|
| `data/metadata/split_before_patient_aware/train_patient_aware_2to1.csv` | Primary training split (2:1 resampled) |
| `data/metadata/split_before_patient_aware/train_no_resample.csv` | Training split without resampling |
| `data/metadata/split_before_patient_aware/val_no_resample.csv` | Validation split |
| `data/metadata/split_before_patient_aware/test_no_resample.csv` | Test split |
| `data/processed_intensity_histogram/histogram_features.csv` | 32-bin intensity histograms for all images |
| `data/processed_pca_features/X_train_pca.npy` | HOG+PCA feature matrix (train) |

## Saved Models

All trained models are committed in `reports/models/`:

| File | Type | Description |
|---|---|---|
| `svm_hogpca_model.joblib` | joblib | SVM on HOG+PCA features |
| `rf_hogpca_model.joblib` | joblib | Random Forest on HOG+PCA features |
| `svm_intensity_model.joblib` | joblib | SVM on histogram features |
| `rf_intensity_model.joblib` | joblib | Random Forest on histogram features |
| `histogram_svm_model.joblib` | joblib | SVM variant (histogram) |
| `histogram_rf_model.joblib` | joblib | RF variant (histogram) |
| `histogram_scaler.joblib` | joblib | StandardScaler fitted on histogram features |
| `hog_pca_logreg_pipeline.pkl` | pickle | HOG+PCA+LogReg sklearn pipeline |
| `hog_pca_logreg_GridSearch_pipeline.pkl` | pickle | GridSearch-tuned variant |
| `hog_pca_logreg_unsampled_pipeline.pkl` | pickle | Unsampled variant |
| `cnn_model.pth` | PyTorch | Custom CNN weights |
| `resnet_resampled.pth` | PyTorch | ResNet18 fine-tuned (resampled) |
| `resnet_unsampled.pth` | PyTorch | ResNet18 fine-tuned (no resampling) |
