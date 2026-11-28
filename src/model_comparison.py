"""
model_comparison.py

Trains and compares 5 candidate models on the same data,
tracking accuracy, F1, and training time.
"""

import time
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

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

results = []

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42),
    "LightGBM": lgb.LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=42, verbose=-1),
    "XGBoost": xgb.XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=42),
    "CatBoost": CatBoostClassifier(iterations=200, verbose=0, random_state=42),
}

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")

    results.append({
        "model": name,
        "train_time_sec": round(train_time, 2),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
    })
    print(f"{name}: {train_time:.2f}s | acc={acc:.4f} | macro_f1={f1:.4f}")

results_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
print("\n=== Comparison Results ===")
print(results_df.to_string(index=False))