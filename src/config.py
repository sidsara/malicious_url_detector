"""Project-wide configuration constants."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "dataset" if (DATA_DIR / "dataset").exists() else WORKSPACE_ROOT / "data" / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "cache"
LOG_FILE = PROJECT_ROOT / "training.log"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MAX_TFIDF_FEATURES = 50_000
WORD2VEC_VECTOR_SIZE = 100
SEQUENCE_MAX_LEN = 200
BERT_MAX_LENGTH = 128
TOP_K_FEATURES = 100
PCA_VARIANCE_RATIO = 0.95
DL_EPOCHS = 30
DL_BATCH_SIZE = 64
DL_PATIENCE = 5
LEARNING_RATE = 1e-3
FAST_TUNING = True
FAST_BENCHMARK = True

DEFAULT_MAIN_DATASET = RAW_DATA_DIR / "All.csv"
DEFAULT_LABEL_CANDIDATES = ("label", "Label", "type", "Type", "URL_Type_obf_Type")
DEFAULT_URL_CANDIDATES = ("url", "URL", "uri", "URI", "link", "Link")
DEFAULT_CLASS_NAMES = ["benign", "defacement", "malware", "phishing", "spam"]

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
}
XGB_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 6, 9],
    "learning_rate": [0.01, 0.1, 0.3],
}
SVM_PARAM_GRID = {
    "C": [0.1, 1, 10],
    "gamma": ["scale", "auto"],
    "kernel": ["rbf", "linear"],
}
