"""Streamlit application for the malicious URL detector project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.feature_extraction import extract_handcrafted_features, suspicious_indicators

st.set_page_config(layout="wide", page_title="URL Threat Detector", page_icon="shield")

CUSTOM_CSS = """
<style>
:root {
    --bg: #08131d;
    --panel: #0f1f2e;
    --panel-2: #13283c;
    --text: #f4fbff;
    --muted: #c7d9e8;
    --accent: #2bd67b;
    --danger: #ff6b6b;
    --border: #294862;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stSidebar"] {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102334 0%, #0b1723 100%);
    border-right: 1px solid var(--border);
}

html, body, p, label, span, div, h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"],
[data-testid="stText"],
.stSelectbox label,
.stTextArea label,
.stRadio label {
    color: var(--text) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div,
.stDataFrame,
div[data-baseweb="input"] > div {
    background: #f7fbff !important;
    color: #0b1723 !important;
}

.stButton > button {
    background: var(--accent) !important;
    color: #03130b !important;
    border: 0 !important;
    font-weight: 700 !important;
}

.stButton > button:hover {
    background: #1fb862 !important;
}

.result-badge {
    padding: 0.9rem 1rem;
    border-radius: 8px;
    font-size: 1.15rem;
    font-weight: 700;
    text-align: center;
    color: #03130b;
    background: linear-gradient(90deg, #9ef0ba 0%, #2bd67b 100%);
}

.panel {
    background: linear-gradient(180deg, var(--panel) 0%, var(--panel-2) 100%);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_comparison_table() -> pd.DataFrame:
    """Load the exported comparison table if it exists."""
    path = config.RESULTS_DIR / "comparison_table.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_resource
def load_label_encoder() -> Any:
    """Load the fitted label encoder if available."""
    path = config.MODELS_DIR / "label_encoder.pkl"
    return joblib.load(path) if path.exists() else None


@st.cache_resource
def load_trained_models() -> dict[str, object]:
    """Load trained sklearn models and skip non-model artifacts."""
    skip_tokens = ("encoder", "selector", "history", "transformer", "summary", "placeholder", "extractor")
    models: dict[str, object] = {}
    for file in config.MODELS_DIR.glob("*.pkl"):
        if any(token in file.stem for token in skip_tokens):
            continue
        try:
            model = joblib.load(file)
        except Exception:
            continue
        if hasattr(model, "predict"):
            models[file.stem] = model
    return models


@st.cache_data
def load_dataset_info() -> dict[str, Any]:
    """Inspect the local dataset and summarize scanner compatibility."""
    info = {
        "dataset_mode": "unknown",
        "numeric_feature_count": None,
        "label_column": None,
    }
    dataset_path = config.DEFAULT_MAIN_DATASET
    if not dataset_path.exists():
        return info
    try:
        df = pd.read_csv(dataset_path)
    except Exception:
        return info

    label_candidates = [candidate for candidate in config.DEFAULT_LABEL_CANDIDATES if candidate in df.columns]
    label_column = label_candidates[0] if label_candidates else df.columns[-1]
    url_candidates = [candidate for candidate in config.DEFAULT_URL_CANDIDATES if candidate in df.columns]
    dataset_mode = "raw_url" if url_candidates else "numeric_only"
    numeric_feature_count = len([column for column in df.columns if column != label_column])
    info.update(
        {
            "dataset_mode": dataset_mode,
            "numeric_feature_count": numeric_feature_count,
            "label_column": label_column,
        }
    )
    return info


def make_probability_chart(labels: list[str], probs: list[float]) -> go.Figure:
    """Build a probability bar chart."""
    fig = px.bar(
        x=labels,
        y=probs,
        color=probs,
        color_continuous_scale="RdYlGn_r",
        labels={"x": "Class", "y": "Probability"},
    )
    fig.update_layout(
        height=380,
        paper_bgcolor="#0f1f2e",
        plot_bgcolor="#0f1f2e",
        font_color="#f4fbff",
        coloraxis_showscale=False,
    )
    return fig


def infer_model_input_size(model: Any) -> int | None:
    """Return the expected feature count when exposed by the model."""
    value = getattr(model, "n_features_in_", None)
    if value is not None:
        return int(value)
    booster = getattr(model, "_Booster", None)
    if booster is not None:
        try:
            return int(len(booster.feature_name()))
        except Exception:
            return None
    return None


def model_supports_live_url_prediction(model: Any, dataset_info: dict[str, Any]) -> bool:
    """Return whether a model can consume handcrafted raw-URL features directly."""
    if dataset_info["dataset_mode"] != "raw_url":
        return False
    expected = infer_model_input_size(model)
    return expected in {22, 23}


def render_home_page() -> None:
    """Render the dashboard page."""
    st.title("URL Threat Detector")
    st.write("Cybersecurity dashboard for malicious URL detection using the ISCX-URL-2016 dataset.")
    comparison = load_comparison_table()
    dataset_info = load_dataset_info()

    col1, col2, col3 = st.columns(3)
    col1.metric("Models trained", int(len(comparison)))
    col2.metric("Classes", 5)
    col3.metric("Dataset mode", dataset_info["dataset_mode"])

    chart_path = config.RESULTS_DIR / "class_distribution.png"
    if chart_path.exists():
        st.image(str(chart_path))
    else:
        st.info("Run `python train.py` to generate dataset visualizations.")


def render_scanner_page() -> None:
    """Render the live URL scanner page."""
    st.title("URL Scanner")
    st.write("Analyze one URL and inspect heuristic risk indicators.")

    examples = {
        "Benign": "https://www.google.com",
        "Phishing": "http://paypa1-secure-login.com/verify?account=12345",
        "Malware": "http://download-free-software.ru/setup.exe",
        "Spam": "http://win-iphone-now.biz/claim?user=abc",
        "Defacement": "http://hacked-by-xyz.org/defaced",
    }

    cols = st.columns(len(examples))
    if "scanner_value" not in st.session_state:
        st.session_state["scanner_value"] = ""
    for index, (label, url) in enumerate(examples.items()):
        if cols[index].button(label):
            st.session_state["scanner_value"] = url

    url_input = st.text_area("Enter a URL to analyze", key="scanner_value", height=120)
    models = load_trained_models()
    encoder = load_label_encoder()
    dataset_info = load_dataset_info()
    model_names = list(models.keys()) or ["no_trained_model_available"]
    model_name = st.selectbox("Model selector", options=model_names)

    if dataset_info["dataset_mode"] != "raw_url":
        st.warning(
            "The current trained models were built from a numeric-feature dataset, not from raw URLs. "
            "So this page can show heuristic analysis, but direct model prediction from a typed URL is disabled."
        )

    if st.button("Analyze URL"):
        if not url_input.strip():
            st.warning("Enter a URL first.")
            return

        features = extract_handcrafted_features([url_input])
        indicators = suspicious_indicators(url_input)

        st.subheader("Extracted URL Features")
        st.dataframe(features, use_container_width=True)
        st.subheader("Indicators")
        st.write(indicators)

        if not models or not encoder or model_name not in models:
            st.info("No trained model is available yet. Run `python train.py` first.")
            return

        model = models[model_name]
        if not model_supports_live_url_prediction(model, dataset_info):
            expected = infer_model_input_size(model)
            st.info(
                "Prediction skipped for this model. "
                f"It expects the training dataset feature schema ({expected} features), while the live scanner only has handcrafted URL features."
            )
            return

        try:
            probs = model.predict_proba(features.to_numpy())[0]
            predicted_index = int(probs.argmax())
            predicted_label = encoder.inverse_transform([predicted_index])[0].upper()
            confidence = float(probs[predicted_index])
            risk_score = int((1.0 - confidence) * 100) if predicted_label == "BENIGN" else int(confidence * 100)
            st.markdown(
                f"<div class='result-badge'>Prediction: {predicted_label} | Confidence: {confidence:.2%} | Risk score: {risk_score}/100</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(make_probability_chart(list(encoder.classes_), probs.tolist()), use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed for the selected model: {exc}")


def render_comparison_page() -> None:
    """Render the model comparison page."""
    st.title("Model Comparison")
    df = load_comparison_table()
    if df.empty:
        st.info("No comparison table found yet. Run `python train.py` first.")
        return
    st.dataframe(df, use_container_width=True)
    for metric in ["accuracy", "f1_macro", "roc_auc_macro", "mean_fpr", "train_time_seconds"]:
        st.plotly_chart(px.bar(df, x="model", y=metric, color="family", title=metric), use_container_width=True)


def render_detailed_results_page() -> None:
    """Render detailed result images if they exist."""
    st.title("Detailed Results")
    images = sorted(config.RESULTS_DIR.glob("*_confusion_matrix.png"))
    if not images:
        st.info("No detailed plots are available yet.")
        return
    selected = st.selectbox("Select result plot", options=[image.name for image in images])
    st.image(str(config.RESULTS_DIR / selected))


def render_feature_analysis_page() -> None:
    """Render feature analysis artifacts."""
    st.title("Feature Analysis")
    available = False
    for image_name in ["rf_feature_importance.png", "pca_explained_variance.png", "class_distribution.png"]:
        image_path = config.RESULTS_DIR / image_name
        if image_path.exists():
            available = True
            st.image(str(image_path), caption=image_name)
    if not available:
        st.info("Feature analysis artifacts are not available yet.")


def render_about_page() -> None:
    """Render the about page."""
    st.title("About")
    st.write("This project targets multi-class malicious URL detection on ISCX-URL-2016.")
    st.write("Methodology: numeric feature modeling with optional raw URL NLP, deep learning, and transformer extensions.")
    st.write("Dataset: ISCX-URL-2016")
    st.write("References: scikit-learn, PyTorch, Hugging Face Transformers, Streamlit, Plotly.")


PAGES = {
    "Home / Dashboard": render_home_page,
    "URL Scanner": render_scanner_page,
    "Model Comparison": render_comparison_page,
    "Detailed Results": render_detailed_results_page,
    "Feature Analysis": render_feature_analysis_page,
    "About": render_about_page,
}

selection = st.sidebar.radio("Navigation", list(PAGES.keys()))
PAGES[selection]()
