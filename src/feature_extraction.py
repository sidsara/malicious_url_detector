"""Feature extraction methods for URL classification."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from . import config
from .data_loader import tokenize_url
from .utils import dependency_available, save_artifact

LOGGER = logging.getLogger(__name__)
IP_PATTERN = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
SUSPICIOUS_TLDS = {"ru", "tk", "biz", "xyz", "top", "work", "click", "gq"}


class URLTfidfExtractor:
    """TF-IDF extractor for raw URL strings."""

    def __init__(self) -> None:
        """Initialize word-level and char-level vectorizers."""
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=config.MAX_TFIDF_FEATURES,
        )
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=config.MAX_TFIDF_FEATURES,
            tokenizer=tokenize_url,
            token_pattern=None,
        )

    def fit_transform(self, urls: Iterable[str]) -> sparse.csr_matrix:
        """Fit the vectorizers and return the concatenated sparse matrix."""
        url_list = list(urls)
        char_features = self.char_vectorizer.fit_transform(url_list)
        word_features = self.word_vectorizer.fit_transform(url_list)
        return sparse.hstack([char_features, word_features]).tocsr()

    def transform(self, urls: Iterable[str]) -> sparse.csr_matrix:
        """Transform URLs into the learned TF-IDF feature space."""
        url_list = list(urls)
        char_features = self.char_vectorizer.transform(url_list)
        word_features = self.word_vectorizer.transform(url_list)
        return sparse.hstack([char_features, word_features]).tocsr()


class URLBoWExtractor:
    """Bag-of-words extractor for URL tokens."""

    def __init__(self) -> None:
        """Initialize the count vectorizer."""
        self.vectorizer = CountVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            tokenizer=tokenize_url,
            token_pattern=None,
            max_features=config.MAX_TFIDF_FEATURES,
        )

    def fit_transform(self, urls: Iterable[str]) -> sparse.csr_matrix:
        """Fit the vectorizer and return BoW features."""
        return self.vectorizer.fit_transform(list(urls))

    def transform(self, urls: Iterable[str]) -> sparse.csr_matrix:
        """Transform URLs into BoW features."""
        return self.vectorizer.transform(list(urls))


class Word2VecURLExtractor:
    """Word2Vec-based URL embedding extractor with mean pooling."""

    def __init__(self) -> None:
        """Initialize the extractor and lazily create the gensim model."""
        self.model = None

    def fit_transform(self, urls: Iterable[str]) -> np.ndarray:
        """Train Word2Vec and return mean pooled embeddings."""
        if not dependency_available("gensim"):
            raise ImportError("gensim is required for Word2Vec extraction.")
        from gensim.models import Word2Vec

        sentences = [tokenize_url(url) for url in urls]
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=config.WORD2VEC_VECTOR_SIZE,
            window=5,
            min_count=1,
            workers=1,
            seed=config.RANDOM_STATE,
        )
        return self._embed_sentences(sentences)

    def transform(self, urls: Iterable[str]) -> np.ndarray:
        """Transform URLs into Word2Vec embeddings."""
        if self.model is None:
            raise RuntimeError("Word2Vec extractor must be fitted before transform.")
        sentences = [tokenize_url(url) for url in urls]
        return self._embed_sentences(sentences)

    def _embed_sentences(self, sentences: list[list[str]]) -> np.ndarray:
        """Aggregate token embeddings by simple mean pooling."""
        vectors: list[np.ndarray] = []
        for sentence in sentences:
            token_vectors = [self.model.wv[token] for token in sentence if token in self.model.wv]
            if not token_vectors:
                token_vectors = [np.zeros(config.WORD2VEC_VECTOR_SIZE)]
            vectors.append(np.mean(token_vectors, axis=0))
        return np.vstack(vectors)


class BERTFeatureExtractor:
    """BERT-based embedding extractor with disk caching."""

    def __init__(self, model_name: str = "distilbert-base-uncased") -> None:
        """Initialize the BERT feature extractor."""
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def _lazy_load(self) -> None:
        """Load tokenizer and encoder if transformers is available."""
        if not dependency_available("transformers"):
            raise ImportError("transformers is required for BERT extraction.")
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.tokenizer is None or self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)

    def fit_transform(self, urls: Iterable[str], cache_name: str = "bert_train") -> np.ndarray:
        """Return BERT CLS embeddings and cache them to disk."""
        return self.transform(urls, cache_name=cache_name)

    def transform(self, urls: Iterable[str], cache_name: str = "bert_eval") -> np.ndarray:
        """Encode URLs into CLS embeddings with caching."""
        cache_path = config.CACHE_DIR / f"{cache_name}_{self.model_name.replace('/', '_')}.joblib"
        if cache_path.exists():
            return joblib.load(cache_path)

        self._lazy_load()
        import torch

        url_list = list(urls)
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(url_list), 32):
                batch = url_list[start : start + 32]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=config.BERT_MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                batch_output = self.model(**encoded).last_hidden_state[:, 0, :].cpu().numpy()
                outputs.append(batch_output)
        embeddings = np.vstack(outputs)
        joblib.dump(embeddings, cache_path)
        return embeddings


def _safe_entropy(value: str) -> float:
    """Compute Shannon entropy of a string."""
    if not value:
        return 0.0
    counts = Counter(value)
    total = len(value)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def _extract_tld(parsed) -> str:
    """Extract the top-level domain from a parsed URL."""
    host = parsed.netloc or parsed.path.split("/")[0]
    if "." not in host:
        return "unknown"
    return host.split(".")[-1].lower()


def extract_handcrafted_features(urls: Iterable[str]) -> pd.DataFrame:
    """Compute structural URL features from raw URL strings."""
    rows: list[dict[str, float | int | str]] = []
    for raw_url in urls:
        url = str(raw_url).strip()
        parsed = urlparse(url if "://" in url else f"http://{url}")
        hostname = parsed.netloc or parsed.path.split("/")[0]
        path = parsed.path or ""
        tokens = TOKEN_PATTERN.findall(url.lower())
        digits = sum(char.isdigit() for char in url)
        letters = sum(char.isalpha() for char in url)
        total = max(len(url), 1)
        tld = _extract_tld(parsed)
        row = {
            "url_length": len(url),
            "num_dots": url.count("."),
            "num_hyphens": url.count("-"),
            "num_underscores": url.count("_"),
            "num_slashes": url.count("/"),
            "num_question_marks": url.count("?"),
            "num_equals": url.count("="),
            "num_at": url.count("@"),
            "num_digits": digits,
            "num_letters": letters,
            "digit_ratio": digits / total,
            "letter_ratio": letters / total,
            "has_ip_address": int(bool(IP_PATTERN.search(hostname))),
            "has_https": int(parsed.scheme.lower() == "https"),
            "path_length": len(path),
            "domain_length": len(hostname),
            "num_subdomains": max(hostname.count(".") - 1, 0),
            "tld": tld,
            "entropy": _safe_entropy(url),
            "num_params": len(parse_qs(parsed.query)),
            "longest_word_length": max((len(token) for token in tokens), default=0),
            "avg_word_length": float(np.mean([len(token) for token in tokens])) if tokens else 0.0,
        }
        rows.append(row)
    features = pd.DataFrame(rows)
    encoder = LabelEncoder()
    features["tld_encoded"] = encoder.fit_transform(features["tld"])
    return features.drop(columns=["tld"])


def extract_numeric_dataset_features(df: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """Return numeric features from an already engineered dataset."""
    numeric_columns = [column for column in df.columns if column != label_column]
    return df[numeric_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def combine_features(
    handcrafted_df: pd.DataFrame,
    tfidf_matrix: sparse.spmatrix,
) -> sparse.csr_matrix:
    """Concatenate handcrafted dense features with sparse TF-IDF features."""
    dense_block = sparse.csr_matrix(handcrafted_df.to_numpy(dtype=np.float32))
    return sparse.hstack([dense_block, tfidf_matrix]).tocsr()


def suspicious_indicators(url: str) -> list[str]:
    """Generate simple heuristic explanations for a URL."""
    features = extract_handcrafted_features([url]).iloc[0]
    indicators: list[str] = []
    parsed = urlparse(url if "://" in url else f"http://{url}")
    tld = _extract_tld(parsed)
    if features["has_ip_address"]:
        indicators.append("Contains an IP address")
    if not features["has_https"]:
        indicators.append("Does not use HTTPS")
    if features["entropy"] > 4.5:
        indicators.append("High character entropy")
    if tld in SUSPICIOUS_TLDS:
        indicators.append(f"Uses uncommon TLD: .{tld}")
    if features["num_question_marks"] > 0 or features["num_params"] > 2:
        indicators.append("Contains several query parameters")
    if features["digit_ratio"] > 0.3:
        indicators.append("Contains many digits")
    return indicators or ["No strong heuristic warning found"]


def persist_feature_extractor(extractor: object, filename: str) -> Path:
    """Persist a feature extractor in the models directory."""
    path = config.MODELS_DIR / filename
    save_artifact(extractor, path)
    return path
