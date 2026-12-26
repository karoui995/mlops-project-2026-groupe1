import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "data/raw/fraud_oracle.csv"
TARGET = "FraudFound_P"
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def load():
    df = pd.read_csv(DATA).drop(columns=["PolicyNumber"])  # identifiant, inutile
    return df.drop(columns=[TARGET]), df[TARGET]


def build(cat_cols, num_cols, estimator):
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", estimator)])


def main():
    X, y = load()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraudguard")

    candidates = [
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            0.15,
        ),
        (
            "LogisticRegression",
            LogisticRegression(class_weight="balanced", max_iter=2000),
            0.5,
        ),
    ]

    for name, estimator, threshold in candidates:
        with mlflow.start_run(run_name=name):
            model = build(cat, num, estimator).fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            pred = (proba >= threshold).astype(int)

            mlflow.log_params(
                {"model": name, "threshold": threshold, "class_weight": "balanced"}
            )
            mlflow.log_metrics(
                {
                    "f1": f1_score(y_te, pred),
                    "recall_fraud": recall_score(y_te, pred),
                    "pr_auc": average_precision_score(y_te, proba),
                }
            )
            mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name="fraudguard",
                skops_trusted_types=TRUSTED_TYPES,
            )


if __name__ == "__main__":
    main()