"""Utility helpers for the malicious URL detector project."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from . import config


def ensure_directories() -> None:
    """Create the project directories if they do not already exist."""
    for path in (
        config.DATA_DIR,
        config.MODELS_DIR,
        config.RESULTS_DIR,
        config.CACHE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    """Configure and return the project logger."""
    ensure_directories()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    return logging.getLogger("malicious_url_detector")


def set_seed(seed: int = config.RANDOM_STATE) -> None:
    """Set all available random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def save_artifact(obj: Any, path: Path) -> None:
    """Persist a Python object with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_artifact(path: Path) -> Any:
    """Load a joblib artifact from disk."""
    return joblib.load(path)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a JSON-serializable dictionary to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def slugify(name: str) -> str:
    """Convert a display name to a file-friendly slug."""
    safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in name)
    return "_".join(part for part in safe.split("_") if part)


def dependency_available(module_name: str) -> bool:
    """Return whether an optional dependency can be imported."""
    try:
        __import__(module_name)
        return True
    except Exception:
        return False

