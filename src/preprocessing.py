import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Convert target to binary
    df["churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Drop original target column
    df.drop(columns=["Churn"], inplace=True)

    # Standardize column names
    df.columns = [c.lower() for c in df.columns]

    return df
