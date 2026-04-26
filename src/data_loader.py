"""Dataset loading and preprocessing utilities."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from . import config
from .utils import save_artifact

LOGGER = logging.getLogger(__name__)
TOKEN_SPLIT_PATTERN = re.compile(r"[\/\.\-_?=&:#]+")


@dataclass
class DatasetBundle:
    """Container holding the loaded dataset and metadata."""

    dataframe: pd.DataFrame
    X_raw: pd.Series
    X_numeric: pd.DataFrame
    y: np.ndarray
    label_encoder: LabelEncoder
    url_column: str | None
    label_column: str
    dataset_mode: str


def discover_dataset_files(data_dir: Path = config.RAW_DATA_DIR) -> list[Path]:
    """Return the list of CSV files available for the project dataset."""
    return sorted(
        file
        for file in data_dir.glob("*.csv")
        if not file.name.startswith("._") and file.is_file()
    )


def detect_label_column(df: pd.DataFrame) -> str:
    """Detect the label column in a dataset."""
    for candidate in config.DEFAULT_LABEL_CANDIDATES:
        if candidate in df.columns:
            return candidate
    object_columns = [col for col in df.columns if df[col].dtype == "object"]
    if object_columns:
        return object_columns[-1]
    return df.columns[-1]


def detect_url_column(df: pd.DataFrame, label_column: str) -> str | None:
    """Detect a URL column when it exists."""
    for candidate in config.DEFAULT_URL_CANDIDATES:
        if candidate in df.columns:
            return candidate
    for column in df.columns:
        if column == label_column:
            continue
        if not (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        ):
            continue
        series = df[column].dropna().astype(str)
        if not series.empty and series.str.contains(r"[/:.]").mean() > 0.5:
            return column
    return None


def clean_url(url: str) -> str:
    """Normalize a URL string."""
    value = str(url).strip().lower()
    value = re.sub(r"^https?://", "", value)
    value = re.sub(r"\s+", "", value)
    return value


def tokenize_url(url: str) -> list[str]:
    """Tokenize a URL string using path and punctuation delimiters."""
    cleaned = clean_url(url)
    return [token for token in TOKEN_SPLIT_PATTERN.split(cleaned) if token]


def plot_class_distribution(labels: pd.Series, output_path: Path) -> None:
    """Save a class distribution bar chart."""
    counts = labels.value_counts().sort_index()
    plt.figure(figsize=(10, 5))
    counts.plot(kind="bar", color="#2ecc71")
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def load_dataset(
    dataset_path: Path | None = None,
    save_encoder: bool = True,
) -> DatasetBundle:
    """Load a dataset CSV and prepare labels and optional raw URL text.

    Parameters
    ----------
    dataset_path:
        Path to the CSV file. If omitted, `All.csv` is used.
    save_encoder:
        Whether to persist the fitted label encoder.

    Returns
    -------
    DatasetBundle
        Structured bundle containing raw text, numeric features, labels, and metadata.
    """
    dataset_path = dataset_path or config.DEFAULT_MAIN_DATASET
    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset from {dataset_path}") from exc

    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    label_column = detect_label_column(df)
    url_column = detect_url_column(df, label_column)
    dataset_mode = "raw_url" if url_column else "numeric_only"

    df = df.dropna(subset=[label_column]).copy()
    df[label_column] = df[label_column].astype(str).str.strip().str.lower()

    if url_column:
        df[url_column] = df[url_column].fillna("").astype(str).map(clean_url)
        X_raw = df[url_column]
        numeric_columns = [
            column
            for column in df.columns
            if column not in {label_column, url_column}
            and pd.api.types.is_numeric_dtype(df[column])
        ]
    else:
        X_raw = pd.Series([""] * len(df), index=df.index, name="url_placeholder")
        numeric_columns = [column for column in df.columns if column != label_column]

    X_numeric = (
        df[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[label_column])

    if save_encoder:
        save_artifact(encoder, config.MODELS_DIR / "label_encoder.pkl")

    plot_class_distribution(df[label_column], config.RESULTS_DIR / "class_distribution.png")

    LOGGER.info(
        "Loaded dataset %s with shape=%s mode=%s label_column=%s url_column=%s",
        dataset_path.name,
        df.shape,
        dataset_mode,
        label_column,
        url_column,
    )
    return DatasetBundle(
        dataframe=df,
        X_raw=X_raw,
        X_numeric=X_numeric,
        y=y,
        label_encoder=encoder,
        url_column=url_column,
        label_column=label_column,
        dataset_mode=dataset_mode,
    )


def stratified_split(
    X: Any,
    y: np.ndarray,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """Perform a stratified train-test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
