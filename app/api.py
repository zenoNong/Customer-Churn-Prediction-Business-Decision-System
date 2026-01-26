from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = "models/random_forest.pkl"
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0"
)

# -----------------------
# Input Schema (Business-level)
# -----------------------
class CustomerData(BaseModel):
    tenure: int
    monthlycharges: float
    totalcharges: float
    gender: str
    seniorcitizen: int
    partner: str
    dependents: str
    contract: str
    paymentmethod: str
    internetservice: str

    # Engineered / behavioral
    is_new_customer: int
    high_monthly_charge: int
    is_auto_payment: int
    is_month_to_month: int
    is_long_term_contract: int
    engagement_score: int
    support_tickets_last_30_days: int
    avg_resolution_time: float
    sentiment_score: float


# -----------------------
# Helper: build full feature row
# -----------------------
def build_feature_row(data: CustomerData) -> pd.DataFrame:
    row = data.dict()

    # 🔒 Add missing categorical columns with SAFE defaults
    defaults = {
        "phoneservice": "Yes",
        "multiplelines": "No",
        "onlinesecurity": "No",
        "onlinebackup": "No",
        "deviceprotection": "No",
        "techsupport": "No",
        "streamingtv": "No",
        "streamingmovies": "No",
        "paperlessbilling": "Yes",
        "tenure_bucket": "0-6"
    }

    for col, default in defaults.items():
        row[col] = default

    return pd.DataFrame([row])


# -----------------------
# Health check
# -----------------------
@app.get("/")
def health():
    return {"status": "running"}


# -----------------------
# Prediction endpoint
# -----------------------
@app.post("/predict")
def predict_churn(data: CustomerData):
    input_df = build_feature_row(data)

    churn_prob = model.predict_proba(input_df)[0][1]

    if churn_prob >= 0.7:
        risk = "HIGH"
    elif churn_prob >= 0.4:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "churn_probability": round(float(churn_prob), 4),
        "risk_level": risk
    }
