"""
evaluate.py

Evaluates the final trained model on the held-out test set.
Produces classification metrics, confusion matrix, ROC curves,
SHAP explanations, and feature importance.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
from scipy.sparse import hstack, csr_matrix

# --- Load model, vectorizer, and test data ---
model = joblib.load("models/lightgbm_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
test_df = pd.read_csv("data/processed/test.csv")

X_test_text = tfidf.transform(test_df["combined_text"])
numeric_cols = [
    "num_comments", "num_labels", "title_len", "body_len",
    "has_code_block", "author_association_encoded", "day_of_week_encoded",
]
X_test_num = csr_matrix(test_df[numeric_cols].astype(float).values)
X_test = hstack([X_test_text, X_test_num]).tocsr()

y_test = test_df["priority_encoded"]
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

class_names = ["low", "medium", "high"]  # matches our encoding order from Phase 5
accuracy = accuracy_score(y_test, y_pred)
precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)

print(f"Overall Accuracy: {accuracy:.4f}\n")
print(classification_report(y_test, y_pred, target_names=class_names))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
plt.show()
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])  # one-hot for multi-class ROC

plt.figure(figsize=(7, 6))
for i, class_name in enumerate(class_names):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (One-vs-Rest)")
plt.legend()
plt.tight_layout()
plt.savefig("models/roc_curves.png")
plt.show()
# SHAP for tree models is fast via TreeExplainer
explainer = shap.TreeExplainer(model)

# Use a sample for speed — SHAP on the full test set can be slow
sample_size = min(200, X_test.shape[0])
X_sample = X_test[:sample_size].toarray()  # convert sparse to dense for SHAP

shap_values = explainer.shap_values(X_sample)

# Get feature names: TF-IDF vocab + numeric columns
feature_names = list(tfidf.get_feature_names_out()) + numeric_cols

# Summary plot for the 'high' priority class (index 2)
plt.figure()
shap.summary_plot(
    shap_values[:, :, 2] if isinstance(shap_values, np.ndarray) else shap_values[2],
    X_sample,
    feature_names=feature_names,
    show=False,
    max_display=15,
)
plt.title("SHAP Summary — Impact on 'High Priority' Prediction")
plt.tight_layout()
plt.savefig("models/shap_summary_high.png")
plt.show()
importances = model.feature_importances_
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
}).sort_values("importance", ascending=False).head(20)

plt.figure(figsize=(8, 8))
sns.barplot(data=importance_df, x="importance", y="feature")
plt.title("Top 20 Feature Importances (LightGBM built-in)")
plt.tight_layout()
plt.savefig("models/feature_importance.png")
plt.show()

print(importance_df)