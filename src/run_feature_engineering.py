import pandas as pd
from feature_engineering import build_features

INPUT_PATH = "data/processed/churn_clean.csv"
OUTPUT_PATH = "data/processed/churn_features.csv"

df = pd.read_csv(INPUT_PATH)
df_features = build_features(df)

df_features.to_csv(OUTPUT_PATH, index=False)
print("Feature engineering completed.")
