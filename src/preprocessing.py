"""
preprocessing.py

Cleans raw GitHub issue data: handles missing text, encodes categorical
features, engineers new features, and splits into train/test sets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import ast


def load_raw_data(path: str = "data/raw/github_issues_raw.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset="id").reset_index(drop=True)
    return df


def parse_labels_column(df: pd.DataFrame) -> pd.DataFrame:
    """Converts the stringified list in 'labels' back into an actual Python list."""
    df["labels"] = df["labels"].apply(ast.literal_eval)
    return df


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills missing text, strips leaking bot commands (e.g. '/priority critical-urgent'),
    and builds the combined text field used for TF-IDF.
    """
    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")

    # Lowercase FIRST, so command-stripping regex can't miss case variants
    # like "/Priority" vs "/priority".
    combined = (df["title"] + " " + df["title"] + " " + df["body"]).str.lower()

    # Remove bot slash-commands that directly leak the target label into
    # text features (Kubernetes maintainers set priority via "/priority <level>").
    combined = combined.str.replace(r"/priority[\s\-\w]*", "", regex=True)
    combined = combined.str.replace(r"/kind[\s\-\w]*", "", regex=True)
    combined = combined.str.replace(r"/sig[\s\-\w]*", "", regex=True)

    df["body_is_empty"] = (df["body"].str.strip() == "")
    df["combined_text"] = combined

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates numeric/categorical features from raw metadata."""

    df["title_len"] = df["title"].str.len()
    df["body_len"] = df["body"].str.len()
    df["has_code_block"] = df["body"].str.contains("```", regex=False)

    df["created_at"] = pd.to_datetime(df["created_at"])
    df["day_of_week"] = df["created_at"].dt.day_name()

    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encodes categorical columns. Returns the encoded df
    and a dict of fitted encoders (needed later for the Streamlit app
    to encode new user input the same way).
    """
    encoders = {}
    categorical_cols = ["author_association", "day_of_week"]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col + "_encoded"] = le.fit_transform(df[col])
        encoders[col] = le

    return df, encoders


def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Encodes priority (low/medium/high) into 0/1/2, preserving order."""
    priority_order = ["low", "medium", "high"]
    le = LabelEncoder()
    le.fit(priority_order)  # ensures consistent 0=low, 1=medium, 2=high
    df["priority_encoded"] = le.transform(df["priority"])
    return df, le


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits data into train/test sets, stratified by priority class
    to preserve class balance in both splits.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["priority_encoded"],
        random_state=random_state,
    )
    return train_df, test_df


def run_preprocessing_pipeline(
    raw_path: str = "data/raw/github_issues_raw.csv",
    output_dir: str = "data/processed",
) -> None:
    """Runs the full cleaning + feature engineering + split pipeline and saves outputs."""
    import os
    import joblib

    df = load_raw_data(raw_path)
    df = parse_labels_column(df)
    df = clean_text(df)
    df = engineer_features(df)
    df, cat_encoders = encode_categoricals(df)
    df, target_encoder = encode_target(df)

    train_df, test_df = split_data(df)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)

    # Save encoders now — the Streamlit app will need these later
    joblib.dump(cat_encoders, "models/categorical_encoders.pkl")
    joblib.dump(target_encoder, "models/target_encoder.pkl")

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Train class balance:\n{train_df['priority'].value_counts(normalize=True)}")
    print(f"Test class balance:\n{test_df['priority'].value_counts(normalize=True)}")


if __name__ == "__main__":
    run_preprocessing_pipeline()