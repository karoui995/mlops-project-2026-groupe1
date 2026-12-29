import json

import pandas as pd

df = pd.read_csv("data/raw/fraud_oracle.csv").drop(columns=["PolicyNumber", "FraudFound_P"])
row = json.loads(df.iloc[[0]].to_json(orient="records"))[0]
with open("sample_claim.json", "w", encoding="utf-8") as f:
    json.dump({"features": row}, f, indent=2)
