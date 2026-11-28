"""Predict GitHub issue priority and explain the model's decision."""

import re
from pathlib import Path

import joblib
import numpy as np
import shap
import streamlit as st
from scipy.sparse import csr_matrix, hstack

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
PRIORITY_COLORS = {"high": "red", "medium": "orange", "low": "green"}
FEATURE_LABELS = [
    "Comment count", "Label count", "Title length", "Description length",
    "Contains a code block", "Author association", "Day opened",
]
EXAMPLES = {
    "Production incident": {
        "issue_title": "Cluster nodes randomly crash with OOM errors in production",
        "issue_body": (
            "Three nodes went down this week with the same kernel panic. "
            "Workloads are being evicted and several production services are unavailable."
        ),
        "num_comments": 8,
        "num_labels": 3,
    },
    "Documentation typo": {
        "issue_title": "Typo in the kubectl apply documentation",
        "issue_body": 'The examples page spells "receive" as "recieve".',
        "num_comments": 0,
        "num_labels": 1,
    },
}

st.set_page_config(page_title="IssueTriage AI", page_icon="🎯", layout="wide")
st.markdown("""
<style>
    .block-container {
        max-width: 1200px;
        padding-top: clamp(3rem, 6vw, 5rem);
        padding-bottom: 4rem;
    }
    .triage-hero {
        background: radial-gradient(ellipse at 100% 0%, #174b65 0%, transparent 66%),
                    #101e34;
        border: 1px solid #2b4258;
        border-radius: 24px;
        padding: clamp(1.5rem, 5vw, 3.25rem);
        margin-bottom: 0.75rem;
    }
    .triage-hero h1 {
        color: #f8fafc;
        font-size: clamp(2rem, 5vw, 3.75rem);
        font-weight: 800;
        letter-spacing: -0.055em;
        line-height: 1.1;
        padding: 0.3rem 0 0.5rem;
    }
    .triage-hero p { color: #cbd8e7; margin: 0; max-width: 42rem; }
    .triage-hero .triage-brand {
        color: #a5f3fc;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-radius: 18px;
    }
    [data-testid="stHeaderActionElements"] { display: none; }
    [data-testid="stMetricValue"] { font-weight: 750; }
    [data-testid="stFormSubmitButton"] button { min-height: 2.75rem; }
</style>
<header class="triage-hero">
    <p class="triage-brand">IssueTriage AI</p>
    <h1>Predict GitHub issue priority</h1>
    <p>Enter an issue to see its predicted priority and which signals influenced it.
       The model was trained on Kubernetes issues.</p>
</header>
""", unsafe_allow_html=True)



@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "lightgbm_model.pkl")
    tfidf = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    cat_encoders = joblib.load(MODELS_DIR / "categorical_encoders.pkl")
    target_encoder = joblib.load(MODELS_DIR / "target_encoder.pkl")
    explainer = shap.TreeExplainer(model)
    return model, tfidf, cat_encoders, target_encoder, explainer


model, tfidf, cat_encoders, target_encoder, explainer = load_artifacts()
def preprocess_input(
    title: str,
    body: str,
    num_comments: int,
    num_labels: int,
    author_association: str,
    day_of_week: str,
) -> csr_matrix:
    """
    Transforms raw user input into the exact same feature format
    the model was trained on. Must mirror preprocessing.py exactly.
    """
    # Same leak-cleaning + lowercasing logic as training
    combined = f"{title} {title} {body}".lower()
    combined = re.sub(r"/priority[\s\-\w]*", "", combined)
    combined = re.sub(r"/kind[\s\-\w]*", "", combined)
    combined = re.sub(r"/sig[\s\-\w]*", "", combined)

    text_features = tfidf.transform([combined])

    title_len = len(title)
    body_len = len(body)
    has_code_block = "```" in body

    # Encode categoricals using the SAME fitted encoders from training
    author_encoded = cat_encoders["author_association"].transform([author_association])[0]
    day_encoded = cat_encoders["day_of_week"].transform([day_of_week])[0]

    numeric_features = csr_matrix(np.array([[
        num_comments, num_labels, title_len, body_len,
        has_code_block, author_encoded, day_encoded,
    ]], dtype=float))

    return hstack([text_features, numeric_features]).tocsr()

def load_example(example_name, default_author, default_day):
    st.session_state.update(EXAMPLES[example_name])
    st.session_state.update(author_association=default_author, day_of_week=default_day)
    st.session_state.pop("prediction", None)


def predict(title, body, num_comments, num_labels, author_association, day_of_week):
    features = preprocess_input(
        title, body, num_comments, num_labels, author_association, day_of_week,
    )
    class_index = int(model.predict(features)[0])
    scores = model.predict_proba(features)[0]
    label = target_encoder.inverse_transform([class_index])[0]

    shap_values = explainer.shap_values(features.toarray())
    if isinstance(shap_values, list):
        contributions = shap_values[class_index][0]
    else:
        contributions = shap_values[0, :, class_index]

    feature_names = [
        f'Text term “{term}”' for term in tfidf.get_feature_names_out()
    ] + FEATURE_LABELS
    ranked = sorted(
        zip(feature_names, contributions), key=lambda item: abs(item[1]), reverse=True,
    )
    return {
        "title": title,
        "label": label,
        "confidence": scores[class_index],
        "scores": sorted(zip(target_encoder.classes_, scores), key=lambda item: -item[1]),
        "drivers": [(name, impact) for name, impact in ranked[:10] if impact != 0],
    }


author_options = list(cat_encoders["author_association"].classes_)
day_options = list(cat_encoders["day_of_week"].classes_)
input_column, output_column = st.columns([5, 4], gap="large")

with input_column, st.container(border=True):
    st.subheader("Issue details")
    st.caption("Try an example or enter your own issue.")
    for example_name, column in zip(EXAMPLES, st.columns(len(EXAMPLES))):
        column.button(
            example_name,
            width="stretch",
            on_click=load_example,
            args=(example_name, author_options[0], day_options[0]),
        )

    st.session_state.setdefault("num_comments", 2)
    st.session_state.setdefault("num_labels", 2)

    with st.form("issue_details", border=False):
        title = st.text_input(
            "Issue title (required)", key="issue_title",
            placeholder="e.g. Pod fails to start with CrashLoopBackOff",
        )
        body = st.text_area(
            "Issue description", key="issue_body", height=160,
            placeholder="Add the issue description, including any logs or steps to reproduce.",
        )
        comments_column, labels_column = st.columns(2)
        num_comments = comments_column.number_input("Comments", min_value=0, key="num_comments")
        num_labels = labels_column.number_input("Labels", min_value=0, key="num_labels")
        author_column, day_column = st.columns(2)
        author_association = author_column.selectbox(
            "Author association", author_options, key="author_association",
        )
        day_of_week = day_column.selectbox("Day opened", day_options, key="day_of_week")
        submitted = st.form_submit_button("Predict priority", type="primary", width="stretch")

    if submitted:
        if not title.strip():
            st.session_state.pop("prediction", None)
            st.warning("Enter an issue title to get a prediction.")
        else:
            with st.spinner("Analyzing issue…"):
                st.session_state.prediction = predict(
                    title, body, num_comments, num_labels, author_association, day_of_week,
                )

with output_column, st.container(border=True):
    st.subheader("Triage results")
    result = st.session_state.get("prediction")
    if result is None:
        st.info("Submit an issue to see its predicted priority, class scores, and top contributing features.")
    else:
        st.text(result["title"])
        label = result["label"]
        st.badge(f"{label.title()} priority", color=PRIORITY_COLORS[label])
        st.metric("Model confidence", f'{result["confidence"]:.1%}')

        st.markdown("**Priority scores**")
        for priority, score in result["scores"]:
            st.progress(float(score), text=f"{priority.title()} · {score:.1%}")

        with st.expander("What influenced this result?", expanded=True):
            st.caption(f"Top SHAP contributions for the {label} priority class.")
            if not result["drivers"]:
                st.info("No individual feature contributions were detected.")
            for name, impact in result["drivers"]:
                direction = "Supports" if impact > 0 else "Opposes"
                st.text(f"{direction} · {name}")
