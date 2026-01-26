import pandas as pd
import numpy as np

def tenure_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 60, 100],
        labels=["0-6", "6-12", "12-24", "24-60", "60+"]
    )

    return df

def payment_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_auto_payment"] = df["paymentmethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)

    df["high_monthly_charge"] = (
        df["monthlycharges"] > df["monthlycharges"].median()
    ).astype(int)

    return df

def contract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_month_to_month"] = (df["contract"] == "Month-to-month").astype(int)
    df["is_long_term_contract"] = df["contract"].isin(
        ["One year", "Two year"]
    ).astype(int)

    return df

def engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    service_cols = [
        "onlinesecurity", "onlinebackup", "deviceprotection",
        "techsupport", "streamingtv", "streamingmovies"
    ]

    df["engagement_score"] = df[service_cols].apply(
        lambda x: sum(x == "Yes"), axis=1
    )

    return df

def synthetic_support_features(df: pd.DataFrame, random_state=42) -> pd.DataFrame:
    np.random.seed(random_state)
    df = df.copy()

    df["support_tickets_last_30_days"] = np.where(
        df["churn"] == 1,
        np.random.poisson(lam=3, size=len(df)),
        np.random.poisson(lam=1, size=len(df))
    )

    df["avg_resolution_time"] = np.where(
        df["churn"] == 1,
        np.random.normal(loc=48, scale=12, size=len(df)),
        np.random.normal(loc=24, scale=8, size=len(df))
    )

    df["sentiment_score"] = np.where(
        df["churn"] == 1,
        np.random.uniform(-1, 0, size=len(df)),
        np.random.uniform(0, 1, size=len(df))
    )

    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = tenure_features(df)
    df = payment_risk_features(df)
    df = contract_features(df)
    df = engagement_features(df)
    df = synthetic_support_features(df)
    return df
