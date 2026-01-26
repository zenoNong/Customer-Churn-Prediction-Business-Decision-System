from data_validation import load_raw_data, validate_schema
from preprocessing import clean_data

RAW_PATH = "data/raw/telco_churn.csv"
PROCESSED_PATH = "data/processed/churn_clean.csv"

df_raw = load_raw_data(RAW_PATH)
validate_schema(df_raw)

df_clean = clean_data(df_raw)
df_clean.to_csv(PROCESSED_PATH, index=False)

print("Preprocessing completed successfully.")
