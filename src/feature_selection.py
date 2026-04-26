"""Feature selection and dimensionality reduction utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import StandardScaler

from . import config
from .utils import save_artifact

LOGGER = logging.getLogger(__name__)


def select_top_k_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    top_k: int = config.TOP_K_FEATURES,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, RandomForestClassifier, np.ndarray]:
    """Train a random forest and return the top-k feature subset."""
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][: min(top_k, len(importances))]

    plt.figure(figsize=(12, 6))
    labels = (
        [feature_names[index] for index in top_indices]
        if feature_names and len(feature_names) >= len(importances)
        else [f"f_{index}" for index in top_indices]
    )
    plt.bar(range(len(top_indices)), importances[top_indices], color="#1abc9c")
    plt.xticks(range(len(top_indices)), labels, rotation=90)
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "rf_feature_importance.png", dpi=200)
    plt.close()

    save_artifact({"model": model, "top_indices": top_indices}, config.MODELS_DIR / "rf_selector.pkl")
    return X_train[:, top_indices], model, top_indices


def apply_pca(
    X_train: np.ndarray,
    X_test: np.ndarray,
    variance_ratio: float = config.PCA_VARIANCE_RATIO,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scale dense features and reduce them with PCA."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=variance_ratio, random_state=config.RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    plt.figure(figsize=(8, 5))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o")
    plt.axhline(variance_ratio, color="red", linestyle="--")
    plt.xlabel("Components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA explained variance")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "pca_explained_variance.png", dpi=200)
    plt.close()

    artifact = {"scaler": scaler, "pca": pca}
    save_artifact(artifact, config.MODELS_DIR / "pca_transformer.pkl")
    return X_train_pca, X_test_pca, artifact


def apply_select_k_best(
    X_train: sparse.spmatrix,
    y_train: np.ndarray,
    X_test: sparse.spmatrix,
    k: int = config.TOP_K_FEATURES,
) -> tuple[sparse.spmatrix, sparse.spmatrix, SelectKBest]:
    """Apply chi-squared SelectKBest to sparse features."""
    selector = SelectKBest(score_func=chi2, k=min(k, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    save_artifact(selector, config.MODELS_DIR / "select_k_best.pkl")
    return X_train_selected, X_test_selected, selector

