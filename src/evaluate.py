import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)



MODEL_PATH = "models/random_forest.pkl"
DATA_PATH = "data/processed/churn_features.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["churn"])
y = df["churn"]

model = joblib.load(MODEL_PATH)

y_pred_proba = model.predict_proba(X)[:, 1]

roc_auc = roc_auc_score(y, y_pred_proba)
print(f"ROC-AUC: {roc_auc:.4f}")

y_pred = (y_pred_proba >= 0.5).astype(int)

precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

cm = confusion_matrix(y, y_pred)
print(cm)

def recall_at_k(y_true, y_scores, k=0.1):
    cutoff = int(len(y_scores) * k)
    top_k_indices = np.argsort(y_scores)[::-1][:cutoff]
    return y_true.iloc[top_k_indices].sum() / y_true.sum()

recall_top_10 = recall_at_k(y, y_pred_proba, k=0.10)
print(f"Recall@Top10%: {recall_top_10:.4f}")

threshold = 0.35
y_pred_adj = (y_pred_proba >= threshold).astype(int)

print("Adjusted Threshold Metrics:")
print(classification_report(y, y_pred_adj))
