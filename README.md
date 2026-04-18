# CS3244 Pneumonia Detection Project

This repository contains the code, data splits, and notebooks for a chest X-ray classification project using image-based features.

## Project Overview

- `step1_extract_features.py`: extracts intensity histogram features from raw X-ray images and saves them to `histogram_features.csv`.
- `step2_logreg.py`: trains and evaluates a logistic regression model on raw histogram features.
- `step3_pca_logreg.py`: applies PCA to histogram features and trains logistic regression on the reduced feature set.
- `notebooks/`: contains exploratory notebooks and model-training notebooks, including the raw image pipeline and histogram-based experiments.
- `reports/`: stores model output, saved models, and plots.
- `data/`: contains image files, metadata splits, and processed feature data.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Setup

Create and activate a virtual environment before installing dependencies.

macOS / Linux:

```bash
python3 -m venv venv_name
source venv_name/bin/activate
```

Windows:

```powershell
python -m venv venv_name
venv_name\Scripts\Activate.ps1
```

## Usage

### 1. Extract histogram features

This step reads images from the train/validation/test splits and saves intensity histogram features for all images.

```bash
python step1_extract_features.py
```

Expected output:
- `histogram_features.csv`

### 2. Train logistic regression on raw histogram features

```bash
python step2_logreg.py
```

This script evaluates the model on the held-out test split and prints classification metrics and ROC AUC.

### 3. Train PCA + logistic regression

```bash
python step3_pca_logreg.py
```

This script performs PCA on the histogram features, trains logistic regression on the reduced representation, and saves a PCA variance plot.

## Notebook Workflows

The notebooks in `notebooks/` provide interactive experiments and alternate pipelines, including:

- `baselinemodels.ipynb`: baseline SVM / Random Forest experiments.
- `HOG_PCA_Logreg.ipynb`: HOG feature extraction, PCA, and logistic regression.
- `histogram_no_pca_svm_rf.ipynb`: raw histogram features with SVM and Random Forest, without PCA.

## Evaluation Scripts

- `reports/model_comparison.py`: creates combined ROC/PRC plots comparing all 6 models (HOG+PCA+SVM, HOG+PCA+RF, CNN, ResNet, INT+SVM, INT+RF).
- `reports/error_analysis.py`: analyzes model errors and failure patterns with per-model breakdowns and metadata-based analysis.

Run with:
```bash
python reports/model_comparison.py
python reports/error_analysis.py
```

## Data Structure

- `data/image_data/images_224/`: preprocessed X-ray images.
- `data/metadata/split_before_patient_aware/`: patient-aware train/val/test metadata splits.
- `data/processed_pca_features_new/`: saved PCA-transformed features from earlier experiments.
- `histogram_features.csv`: extracted histogram bins for all images.

## Notes

- `step1_extract_features.py` must be run before the histogram-based training scripts.
- The project is designed to keep the train and test splits patient-aware and to evaluate model generalization on held-out data.
