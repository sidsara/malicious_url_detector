"""End-to-end training pipeline for malicious URL detection."""

from __future__ import annotations

import logging
import time

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split

from src import config
from src.data_loader import load_dataset
from src.evaluation import evaluate_predictions, export_comparison_table
from src.feature_extraction import URLBoWExtractor, URLTfidfExtractor, combine_features
from src.feature_selection import apply_pca, apply_select_k_best
from src.hyperparameter_tuning import pso_tune_placeholder, tune_top_ml_models
from src.ml_models import train_ml_models
from src.dl_models import train_dl_models
from src.utils import ensure_directories, save_artifact, set_seed, setup_logging

LOGGER = logging.getLogger(__name__)
CONSOLE = Console()


def main() -> None:
    """Run the training pipeline from dataset loading to artifact export."""
    ensure_directories()
    logger = setup_logging()
    set_seed()
    start_time = time.perf_counter()
    logger.info("Estimated runtime depends on optional dependencies and hardware.")

    bundle = load_dataset()
    class_names = list(bundle.label_encoder.classes_)
    save_artifact(
        {
            "dataset_mode": bundle.dataset_mode,
            "class_names": class_names,
            "label_column": bundle.label_column,
            "url_column": bundle.url_column,
            "numeric_feature_count": int(bundle.X_numeric.shape[1]),
        },
        config.MODELS_DIR / "training_metadata.pkl",
    )

    if bundle.dataset_mode == "raw_url":
        tfidf_extractor = URLTfidfExtractor()
        bow_extractor = URLBoWExtractor()
        X_tfidf = tfidf_extractor.fit_transform(bundle.X_raw.tolist())
        _ = bow_extractor.fit_transform(bundle.X_raw.tolist())
        handcrafted = bundle.X_numeric if not bundle.X_numeric.empty else None
        if handcrafted is None or handcrafted.empty:
            from src.feature_extraction import extract_handcrafted_features

            handcrafted = extract_handcrafted_features(bundle.X_raw.tolist())
        X_primary = combine_features(handcrafted, X_tfidf)
        save_artifact(tfidf_extractor, config.MODELS_DIR / "tfidf_extractor.pkl")
        save_artifact(bow_extractor, config.MODELS_DIR / "bow_extractor.pkl")
    else:
        X_primary = bundle.X_numeric.to_numpy(dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X_primary,
        bundle.y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=bundle.y,
    )

    if hasattr(X_train, "tocsr"):
        X_train_selected, X_test_selected, _selector = apply_select_k_best(X_train, y_train, X_test)
        ml_train_input, ml_test_input = X_train_selected, X_test_selected
    else:
        X_train_pca, X_test_pca, _pca = apply_pca(X_train, X_test)
        ml_train_input, ml_test_input = X_train_pca, X_test_pca

    ml_results = train_ml_models(ml_train_input, ml_test_input, y_train, y_test)
    comparison_rows: list[dict[str, float | str]] = []

    for result in ml_results:
        metrics = evaluate_predictions(
            y_true=y_test,
            y_pred=result.predictions,
            y_proba=result.probabilities,
            class_names=class_names,
            model_name=result.name,
        )
        comparison_rows.append(
            {
                "model": result.name,
                "family": "ML",
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc_macro": metrics["roc_auc_macro"],
                "mean_fpr": metrics["mean_fpr"],
                "train_time_seconds": result.train_time_seconds,
            }
        )

    dl_results = []
    if not hasattr(ml_train_input, "tocsr"):
        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            ml_train_input,
            y_train,
            test_size=0.2,
            random_state=config.RANDOM_STATE,
            stratify=y_train,
        )
        dl_results = train_dl_models(
            X_train=X_subtrain,
            X_val=X_val,
            y_train=y_subtrain,
            y_val=y_val,
            num_classes=len(class_names),
        )
        for result in dl_results:
            metrics = evaluate_predictions(
                y_true=y_val,
                y_pred=result.predictions,
                y_proba=result.probabilities,
                class_names=class_names,
                model_name=result.name,
            )
            comparison_rows.append(
                {
                    "model": result.name,
                    "family": "DL",
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "roc_auc_macro": metrics["roc_auc_macro"],
                    "mean_fpr": metrics["mean_fpr"],
                    "train_time_seconds": float(sum(result.history["train_loss"])),
                }
            )

    ranking_source = sorted(ml_results, key=lambda item: item.test_f1_macro, reverse=True)
    tuned = tune_top_ml_models([(result.name, result.estimator) for result in ranking_source], ml_train_input, y_train)
    pso_tune_placeholder()
    if tuned:
        save_artifact(tuned, config.MODELS_DIR / "tuned_models_summary.pkl")

    comparison_df = export_comparison_table(comparison_rows)

    table = Table(title="Model Summary")
    for column in comparison_df.columns:
        table.add_column(column)
    for row in comparison_df.itertuples(index=False):
        table.add_row(*[str(value) for value in row])
    CONSOLE.print(table)

    elapsed = time.perf_counter() - start_time
    logger.info("Training completed in %.2f seconds", elapsed)


if __name__ == "__main__":
    main()
