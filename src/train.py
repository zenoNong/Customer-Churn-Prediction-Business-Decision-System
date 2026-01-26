import pandas as pd
import mlflow
import mlflow.sklearn
import os
import joblib


os.makedirs("models", exist_ok=True)

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "data/processed/churn_features.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["churn"])
y = df["churn"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

baseline_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

with mlflow.start_run(run_name="LogisticRegression_Baseline"):
    baseline_model.fit(X_train, y_train)

    y_pred_proba = baseline_model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.sklearn.log_model(baseline_model, "model")

    print(f"Baseline ROC-AUC: {roc_auc:.4f}")

rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    ))
])

with mlflow.start_run(run_name="RandomForest"):
    rf_model.fit(X_train, y_train)

    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # Log metrics
    mlflow.log_metric("roc_auc", roc_auc)

    # Log model to MLflow
    mlflow.sklearn.log_model(rf_model, "model")

    joblib.dump(rf_model, "models/random_forest.pkl")

    print(f"Random Forest ROC-AUC: {roc_auc:.4f}")
    print("Model saved to models/random_forest.pkl")
