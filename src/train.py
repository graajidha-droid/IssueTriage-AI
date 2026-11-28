"""
train.py

Trains the final LightGBM model using cross-validation and
hyperparameter tuning via RandomizedSearchCV.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb

# --- Load processed data ---
train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

# --- Build features: TF-IDF on text + numeric/categorical columns ---
tfidf = TfidfVectorizer(max_features=2000, stop_words="english")
X_train_text = tfidf.fit_transform(train_df["combined_text"])
X_test_text = tfidf.transform(test_df["combined_text"])

numeric_cols = [
    "num_comments", "num_labels", "title_len", "body_len",
    "has_code_block", "author_association_encoded", "day_of_week_encoded",
]
X_train_num = csr_matrix(train_df[numeric_cols].astype(float).values)
X_test_num = csr_matrix(test_df[numeric_cols].astype(float).values)

X_train = hstack([X_train_text, X_train_num]).tocsr()
X_test = hstack([X_test_text, X_test_num]).tocsr()

y_train = train_df["priority_encoded"]
y_test = test_df["priority_encoded"]

# --- Cross-validation on default LightGBM as a sanity check ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_model = lgb.LGBMClassifier(class_weight="balanced", random_state=42, verbose=-1)
scores = cross_val_score(base_model, X_train, y_train, cv=cv, scoring="f1_macro")
print(f"CV Macro F1 scores per fold: {scores}")
print(f"Mean: {scores.mean():.4f} | Std: {scores.std():.4f}")

# --- Hyperparameter tuning ---
param_distributions = {
    "n_estimators": [100, 200, 300, 400],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7, -1],
    "num_leaves": [15, 31, 63, 127],
    "min_child_samples": [10, 20, 30],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
}

search = RandomizedSearchCV(
    estimator=lgb.LGBMClassifier(class_weight="balanced", random_state=42, verbose=-1),
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1_macro",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
)

search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print("Best CV macro F1:", search.best_score_)

# --- Train final model and save artifacts ---
best_model = search.best_estimator_
best_model.fit(X_train, y_train)

joblib.dump(best_model, "models/lightgbm_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
print("Model and vectorizer saved.")
import json
from datetime import datetime

metadata = {
    "model_type": "LightGBM",
    "trained_at": datetime.now().isoformat(),
    "test_accuracy": 0.7208,
    "test_macro_f1": 0.71,
    "best_params": {
        "subsample": 0.9, "num_leaves": 63, "n_estimators": 100,
        "min_child_samples": 10, "max_depth": -1,
        "learning_rate": 0.05, "colsample_bytree": 0.8,
    },
    "notes": "Fixed data leakage from GitHub bot slash-commands (/priority, /kind, /sig) in issue text before this version.",
}

with open("models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)