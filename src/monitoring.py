import os

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.model_selection import train_test_split

DATA = "data/raw/fraud_oracle.csv"
TARGET = "FraudFound_P"


def main():
    os.makedirs("reports", exist_ok=True)
    df = pd.read_csv(DATA).drop(columns=["PolicyNumber", TARGET])
    reference, current = train_test_split(df, test_size=0.3, random_state=42)

    # Cas 1 : données de production semblables à l'entraînement
    Report([DataDriftPreset()]).run(current, reference).save_html(
        "reports/drift_stable.html"
    )

    # Cas 2 : dérive simulée (conducteurs plus âgés, franchises plus élevées)
    drifted = current.copy()
    drifted["Age"] = drifted["Age"] + 20
    drifted["Deductible"] = drifted["Deductible"] * 2
    Report([DataDriftPreset()]).run(drifted, reference).save_html(
        "reports/drift_simulated.html"
    )


if __name__ == "__main__":
    main()