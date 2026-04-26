"""Evaluation metrics and plotting utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from . import config
from .utils import save_json, slugify

LOGGER = logging.getLogger(__name__)


def compute_false_positive_rate(conf_matrix: np.ndarray) -> list[float]:
    """Compute one-vs-rest false positive rate per class."""
    rates: list[float] = []
    total = conf_matrix.sum()
    for index in range(conf_matrix.shape[0]):
        tp = conf_matrix[index, index]
        fn = conf_matrix[index, :].sum() - tp
        fp = conf_matrix[:, index].sum() - tp
        tn = total - tp - fn - fp
        rates.append(float(fp / max(fp + tn, 1)))
    return rates


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
) -> Path:
    """Save a normalized confusion matrix heatmap."""
    matrix = confusion_matrix(y_true, y_pred, normalize="true")
    path = config.RESULTS_DIR / f"{slugify(model_name)}_confusion_matrix.png"
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, cmap="viridis", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def save_roc_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    model_name: str,
) -> Path | None:
    """Save one-vs-rest ROC curves when probabilities are available."""
    if y_proba is None:
        return None
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    path = config.RESULTS_DIR / f"{slugify(model_name)}_roc.png"
    plt.figure(figsize=(8, 6))
    for index, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, index], y_proba[:, index])
        plt.plot(fpr, tpr, label=f"{class_name}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title(f"ROC Curves - {model_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def save_precision_recall_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    model_name: str,
) -> Path | None:
    """Save one-vs-rest precision-recall curves."""
    if y_proba is None:
        return None
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    path = config.RESULTS_DIR / f"{slugify(model_name)}_precision_recall.png"
    plt.figure(figsize=(8, 6))
    for index, class_name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_bin[:, index], y_proba[:, index])
        plt.plot(recall, precision, label=f"{class_name}")
    plt.title(f"Precision-Recall Curves - {model_name}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
    model_name: str,
) -> dict[str, Any]:
    """Compute metrics and generate plots for a model."""
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    conf = confusion_matrix(y_true, y_pred)
    fpr_values = compute_false_positive_rate(conf)
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mean_fpr": float(np.mean(fpr_values)),
        "fpr_per_class": fpr_values,
        "classification_report": report,
    }

    if y_proba is not None:
        y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
        metrics["roc_auc_macro"] = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    else:
        metrics["roc_auc_macro"] = float("nan")

    save_confusion_matrix_plot(y_true, y_pred, class_names, model_name)
    save_roc_plot(y_true, y_proba, class_names, model_name)
    save_precision_recall_plot(y_true, y_proba, class_names, model_name)
    save_json(metrics, config.RESULTS_DIR / f"{slugify(model_name)}_metrics.json")
    return metrics


def export_comparison_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Export model comparison table as CSV and styled HTML."""
    df = pd.DataFrame(rows).sort_values(by="f1_macro", ascending=False)
    csv_path = config.RESULTS_DIR / "comparison_table.csv"
    html_path = config.RESULTS_DIR / "comparison_table.html"
    df.to_csv(csv_path, index=False)
    numeric_columns = df.select_dtypes(include=["number"]).columns
    styler = (
        df.style
        .highlight_max(axis=0, subset=numeric_columns, color="#b6fcb6")
        .highlight_min(axis=0, subset=numeric_columns, color="#ffc7c7")
    )
    styler.to_html(html_path)
    return df
