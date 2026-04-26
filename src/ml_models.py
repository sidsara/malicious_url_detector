"""Classical machine learning models for malicious URL detection."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .utils import dependency_available, save_artifact, slugify

LOGGER = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """Container with trained model outputs."""

    name: str
    estimator: Any
    predictions: np.ndarray
    probabilities: np.ndarray | None
    cv_mean_accuracy: float
    test_accuracy: float
    test_f1_macro: float
    train_time_seconds: float


def _optional_classifier_map() -> dict[str, Any]:
    """Return optional third-party classifiers when available."""
    models: dict[str, Any] = {}
    if dependency_available("xgboost"):
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            eval_metric="mlogloss",
            random_state=config.RANDOM_STATE,
            n_jobs=1,
        )
    if dependency_available("lightgbm"):
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(class_weight="balanced", random_state=config.RANDOM_STATE)
    return models


def get_classifiers() -> dict[str, Any]:
    """Build the full classifier registry."""
    rf_estimators = 100 if config.FAST_BENCHMARK else 200
    ada_estimators = 50 if config.FAST_BENCHMARK else 100
    gb_estimators = 30 if config.FAST_BENCHMARK else 100
    classifiers: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Naive Bayes": MultinomialNB(),
        "Gaussian NB": GaussianNB(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_estimators,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=1,
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=ada_estimators, random_state=config.RANDOM_STATE),
        "SVM": (
            LinearSVC(class_weight="balanced", random_state=config.RANDOM_STATE)
            if config.FAST_BENCHMARK
            else SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=config.RANDOM_STATE)
        ),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=gb_estimators, random_state=config.RANDOM_STATE),
    }
    classifiers.update(_optional_classifier_map())
    return classifiers


def _is_sparse_compatible(model_name: str) -> bool:
    """Return whether a model handles sparse input natively."""
    return model_name not in {"Gaussian NB", "K-Nearest Neighbors", "Gradient Boosting"}


def _prepare_matrix(X: Any, model_name: str) -> Any:
    """Convert sparse matrices to dense for models that require it."""
    if sparse.issparse(X) and not _is_sparse_compatible(model_name):
        return X.toarray()
    return X


def train_ml_models(
    X_train: Any,
    X_test: Any,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> list[ModelResult]:
    """Train all configured ML models and return their evaluation outputs."""
    results: list[ModelResult] = []
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    for name, estimator in get_classifiers().items():
        try:
            LOGGER.info("Training ML model: %s", name)
            train_matrix = _prepare_matrix(X_train, name)
            test_matrix = _prepare_matrix(X_test, name)

            if name == "Naive Bayes" and sparse.issparse(train_matrix) is False and np.any(train_matrix < 0):
                LOGGER.warning("Skipping %s because features contain negative values.", name)
                continue

            start = time.perf_counter()
            cv_scores = cross_val_score(
                clone(estimator),
                train_matrix,
                y_train,
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
            )
            estimator.fit(train_matrix, y_train)
            predictions = estimator.predict(test_matrix)
            probabilities = estimator.predict_proba(test_matrix) if hasattr(estimator, "predict_proba") else None
            duration = time.perf_counter() - start

            result = ModelResult(
                name=name,
                estimator=estimator,
                predictions=predictions,
                probabilities=probabilities,
                cv_mean_accuracy=float(np.mean(cv_scores)),
                test_accuracy=float(accuracy_score(y_test, predictions)),
                test_f1_macro=float(f1_score(y_test, predictions, average="macro")),
                train_time_seconds=duration,
            )
            save_artifact(estimator, config.MODELS_DIR / f"{slugify(name)}.pkl")
            results.append(result)
        except Exception as exc:
            LOGGER.exception("Failed to train %s: %s", name, exc)
    return results
