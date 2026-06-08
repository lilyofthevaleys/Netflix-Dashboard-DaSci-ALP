"""
Netflix Mature-Content Prediction - Streamlit App
=================================================
Capstone (ALP) deployment of the CRISP-DM notebook.

This app reuses the EXACT same approach as the notebook:
  - the same derived features (type, release_year, duration_value,
    main_country, main_genre, content_age)
  - plain-pandas preprocessing (get_dummies + manual standardisation)
  - the same three taught classifiers (Logistic Regression, K-NN, Naive Bayes)

Only methods taught in the course are used (pandas, numpy, matplotlib, and the
three sklearn classifiers + train_test_split + metrics).
"""

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

RANDOM_STATE = 42
DATA_PATH = "netflix_titles.csv"
RARE_THRESHOLD = 10

MATURE_RATINGS = {"TV-MA", "R", "NC-17"}
UNKNOWN_RATINGS = {"NR", "UR"}
VALID_RATINGS = {
    "G", "PG", "PG-13", "R", "NC-17",
    "TV-Y", "TV-Y7", "TV-Y7-FV", "TV-G", "TV-PG", "TV-14", "TV-MA",
    "NR", "UR",
}

FEATURE_COLS = ["type", "release_year", "duration_value",
                "main_country", "main_genre", "content_age"]
CATEGORICAL_FEATURES = ["type", "main_country", "main_genre"]
NUMERICAL_FEATURES = ["release_year", "duration_value", "content_age"]


# --------------------------------------------------------------------------- #
# Data preparation (identical logic to the notebook)
# --------------------------------------------------------------------------- #
def first_item(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"
    return str(value).split(",")[0].strip()


def parse_duration_value(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+)", str(value))
    return float(match.group(1)) if match else np.nan


def parse_date_series(series):
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(series, errors="coerce")


@st.cache_data(show_spinner=False)
def load_raw_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = (
        df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    )
    if "show_id" in df.columns:
        df = df.drop_duplicates(subset=["show_id"], keep="first")
    return df


@st.cache_data(show_spinner=False)
def prepare_model_df():
    df = load_raw_data()
    data = df.copy()

    # Fix rows where the duration was accidentally stored in the rating column.
    duration_in_rating = (
        data["rating"].astype(str).str.contains(r"\d+\s*min", regex=True, na=False)
        & data["duration"].isna()
    )
    data.loc[duration_in_rating, "duration"] = data.loc[duration_in_rating, "rating"]
    data.loc[duration_in_rating, "rating"] = np.nan

    # Keep only rows with a clear, valid rating.
    model_df = data[data["rating"].isin(VALID_RATINGS)].copy()
    model_df = model_df[~model_df["rating"].isin(UNKNOWN_RATINGS)].copy()

    # Target + derived features.
    model_df["mature_content"] = model_df["rating"].isin(MATURE_RATINGS).astype(int)
    model_df["duration_value"] = model_df["duration"].apply(parse_duration_value)
    model_df["main_country"] = model_df["country"].apply(first_item)
    model_df["main_genre"] = model_df["listed_in"].apply(first_item)
    year_added = parse_date_series(model_df["date_added"]).dt.year
    model_df["content_age"] = year_added - model_df["release_year"]

    # Missing-value cleaning (median / 'Unknown').
    cleaned = model_df[FEATURE_COLS + ["mature_content"]].copy()
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].fillna("Unknown")
    for col in NUMERICAL_FEATURES:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    return df, model_df, cleaned


def group_rare_categories(frame, frequent_values):
    out = frame.copy()
    for col in ["main_country", "main_genre"]:
        out[col] = out[col].where(out[col].isin(frequent_values[col]), "Other")
    return out


@st.cache_resource(show_spinner=False)
def train_models():
    _, _, cleaned = prepare_model_df()

    # Frequent categories (for rare-category grouping and the sidebar options).
    frequent_values = {}
    for col in ["main_country", "main_genre"]:
        counts = cleaned[col].value_counts()
        frequent_values[col] = list(counts[counts >= RARE_THRESHOLD].index)

    grouped = group_rare_categories(cleaned, frequent_values)
    X_raw = grouped[FEATURE_COLS].copy()
    y = grouped["mature_content"]
    X_encoded = pd.get_dummies(X_raw, columns=CATEGORICAL_FEATURES)
    train_columns = X_encoded.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Manual standardisation using TRAINING statistics only (no leakage).
    train_mean = X_train[NUMERICAL_FEATURES].mean()
    train_std = X_train[NUMERICAL_FEATURES].std().replace(0, 1)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERICAL_FEATURES] = (X_train[NUMERICAL_FEATURES] - train_mean) / train_std
    X_test[NUMERICAL_FEATURES] = (X_test[NUMERICAL_FEATURES] - train_mean) / train_std

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
    }

    metrics_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        })
    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        "F1-score", ascending=False
    ).reset_index(drop=True)

    return {
        "models": models,
        "metrics_df": metrics_df,
        "train_columns": train_columns,
        "train_mean": train_mean,
        "train_std": train_std,
        "frequent_values": frequent_values,
    }


def predict_single(artifacts, user_row, model_name):
    """Apply the exact training preprocessing to one input row and predict."""
    frame = pd.DataFrame([user_row], columns=FEATURE_COLS)
    frame = group_rare_categories(frame, artifacts["frequent_values"])
    encoded = pd.get_dummies(frame, columns=CATEGORICAL_FEATURES)
    encoded = encoded.reindex(columns=artifacts["train_columns"], fill_value=0)
    encoded[NUMERICAL_FEATURES] = (
        (encoded[NUMERICAL_FEATURES] - artifacts["train_mean"]) / artifacts["train_std"]
    )
    model = artifacts["models"][model_name]
    pred = int(model.predict(encoded)[0])
    prob = float(model.predict_proba(encoded)[0, 1])
    return pred, prob


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Netflix Mature-Content Predictor", page_icon="🎬",
                   layout="wide")

st.title("🎬 Netflix Mature-Content Predictor")
st.caption(
    "Capstone (ALP) deployment — CRISP-DM. Predicts whether a Netflix title is "
    "**Mature** (TV-MA / R / NC-17) or **Non-mature**, using Logistic Regression, "
    "K-Nearest Neighbors, or Naive Bayes."
)

df_raw, model_df, cleaned = prepare_model_df()
artifacts = train_models()
metrics_df = artifacts["metrics_df"]

# ---- Sidebar: adjustable parameters ---- #
st.sidebar.header("⚙️ Title parameters")

best_model_name = metrics_df.iloc[0]["Model"]
model_name = st.sidebar.selectbox(
    "Model", list(artifacts["models"].keys()),
    index=list(artifacts["models"].keys()).index(best_model_name),
    help="Naive Bayes maximises recall on mature content; K-NN maximises accuracy.",
)

content_type = st.sidebar.selectbox("Type", ["Movie", "TV Show"])

release_year = st.sidebar.slider(
    "Release year", int(model_df["release_year"].min()),
    int(model_df["release_year"].max()), 2018,
)
year_added = st.sidebar.slider(
    "Year added to Netflix", 2008, 2025, 2021,
)
content_age = year_added - release_year
st.sidebar.caption(f"Content age when added: **{content_age} years**")

if content_type == "Movie":
    duration_value = st.sidebar.slider("Duration (minutes)", 1, 240, 100)
else:
    duration_value = st.sidebar.slider("Number of seasons", 1, 20, 1)

genre_options = sorted(artifacts["frequent_values"]["main_genre"]) + ["Other"]
country_options = sorted(artifacts["frequent_values"]["main_country"]) + ["Other"]
main_genre = st.sidebar.selectbox("Main genre", genre_options)
main_country = st.sidebar.selectbox("Main country", country_options)

user_row = {
    "type": content_type,
    "release_year": release_year,
    "duration_value": float(duration_value),
    "main_country": main_country,
    "main_genre": main_genre,
    "content_age": float(content_age),
}

# ---- Main area ---- #
tab_predict, tab_data, tab_models = st.tabs(
    ["🔮 Prediction", "📊 Training Data", "🏆 Model Performance"]
)

with tab_predict:
    pred, prob = predict_single(artifacts, user_row, model_name)
    label = "Mature" if pred == 1 else "Non-mature"

    col1, col2 = st.columns(2)
    col1.metric("Prediction", label)
    col2.metric("Mature probability", f"{prob:.1%}")

    if pred == 1:
        st.error(f"🔞 Predicted **Mature** content ({model_name}).")
    else:
        st.success(f"✅ Predicted **Non-mature** content ({model_name}).")

    st.progress(prob)
    st.markdown("**Your input**")
    st.dataframe(pd.DataFrame([user_row]), hide_index=True, use_container_width=True)

with tab_data:
    st.subheader("Exploratory Data Analysis of the training data")
    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        df_raw["type"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Content Type Distribution")
        ax.set_xlabel("Type"); ax.set_ylabel("Number of Titles")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig); plt.close(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(5, 4))
        target_counts = model_df["mature_content"].map(
            {0: "Non-mature", 1: "Mature"}
        ).value_counts()
        target_counts.plot(kind="bar", ax=ax)
        ax.set_title("Target: Mature vs Non-mature")
        ax.set_xlabel("Class"); ax.set_ylabel("Number of Titles")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig); plt.close(fig)

    c3, c4 = st.columns(2)

    with c3:
        fig, ax = plt.subplots(figsize=(5, 4))
        model_df["release_year"].dropna().plot(kind="hist", bins=30, ax=ax)
        ax.set_title("Release Year Distribution")
        ax.set_xlabel("Release Year"); ax.set_ylabel("Frequency")
        st.pyplot(fig); plt.close(fig)

    with c4:
        fig, ax = plt.subplots(figsize=(5, 4))
        df_raw["rating"].fillna("Unknown").value_counts().head(12).plot(kind="bar", ax=ax)
        ax.set_title("Top Rating Categories")
        ax.set_xlabel("Rating"); ax.set_ylabel("Number of Titles")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig); plt.close(fig)

    st.markdown("**Correlation of numeric features with the target**")
    heatmap_cols = ["release_year", "duration_value", "content_age", "mature_content"]
    st.dataframe(cleaned[heatmap_cols].corr(numeric_only=True).round(3),
                 use_container_width=True)

with tab_models:
    st.subheader("Model comparison on the held-out test set")
    st.dataframe(metrics_df.round(4), hide_index=True, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    metrics_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ].plot(kind="bar", ax=ax)
    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="lower right", fontsize=8)
    st.pyplot(fig); plt.close(fig)

    st.caption(
        f"Best model by F1-score: **{best_model_name}**. A false negative "
        "(mature content predicted as non-mature) is the costliest error, so "
        "recall on the mature class is the priority metric."
    )
