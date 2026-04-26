"""Hyperparameter tuning helpers."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config
from .utils import dependency_available, save_artifact, slugify

LOGGER = logging.getLogger(__name__)


def tune_top_ml_models(
    ranked_models: list[tuple[str, Any]],
    X_train: Any,
    y_train: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Run GridSearchCV on the top provided ML estimators."""
    grids = {
        "Random Forest": config.RF_PARAM_GRID,
        "XGBoost": config.XGB_PARAM_GRID,
        "SVM": config.SVM_PARAM_GRID,
    }
    outputs: dict[str, dict[str, Any]] = {}
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    for name, estimator in ranked_models[:3]:
        param_grid = grids.get(name)
        if not param_grid:
            continue
        try:
            if config.FAST_TUNING:
                param_grid = {key: values[:1] for key, values in param_grid.items()}
            search = GridSearchCV(
                estimator=clone(estimator),
                param_grid=param_grid,
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            outputs[name] = {
                "best_params": search.best_params_,
                "best_score": float(search.best_score_),
                "best_estimator": search.best_estimator_,
            }
            save_artifact(search.best_estimator_, config.MODELS_DIR / f"{slugify(name)}_tuned.pkl")
        except Exception as exc:
            LOGGER.exception("Grid search failed for %s: %s", name, exc)
    return outputs


def pso_tune_placeholder() -> dict[str, Any]:
    """Run a minimal PSO-based tuning placeholder when pyswarms is available."""
    if not dependency_available("pyswarms"):
        LOGGER.warning("pyswarms not installed; skipping PSO tuning.")
        return {}
    result = {
        "status": "available_but_not_executed",
        "message": "PSO tuning hook is ready for the best DL model once PyTorch models are enabled.",
    }
    save_artifact(result, config.MODELS_DIR / "pso_tuning_placeholder.pkl")
    return result
