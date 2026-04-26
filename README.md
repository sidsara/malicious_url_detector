# Malicious URL Detector

Production-style Python project for malicious URL detection on the ISCX-URL-2016 dataset.

## Features

- Robust dataset loading with support for raw URL datasets and pre-engineered numeric datasets
- Traditional ML baselines with cross-validation and persisted models
- Optional deep learning, BERT, SHAP, PSO, XGBoost, and LightGBM support when dependencies are installed
- Streamlit dashboard for model comparison and live URL analysis
- Exported metrics, plots, and comparison tables in `results/`

## Project Layout

```text
malicious_url_detector/
├── app.py
├── train.py
├── run.bat
├── requirements.txt
├── README.md
├── data/
├── models/
├── results/
└── src/
```

## Dataset

Place the ISCX-URL-2016 files inside `data/dataset/`.

The current implementation supports two dataset modes:

1. Raw URL mode: a CSV contains a URL column plus a label column.
2. Numeric mode: the CSV already contains engineered features and one label column.

The provided `All.csv` in this workspace is numeric mode, so training can run immediately.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the full pipeline first:

```bash
python train.py
```

Then launch the app:

```bash
streamlit run app.py
```

On Windows, both steps can be chained with:

```bash
run.bat
```

## Outputs

- Saved models: `models/`
- Metrics and plots: `results/`
- Training log: `training.log`

## Screenshots

- Dashboard screenshot placeholder
- URL scanner screenshot placeholder
- Model comparison screenshot placeholder

## Notes

- Optional modules degrade gracefully when a dependency is missing.
- Deep learning and BERT features are enabled only when their libraries are installed.
