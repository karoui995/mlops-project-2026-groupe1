import shutil

import mlflow
import mlflow.sklearn
import pandas as pd
from prefect import flow, get_run_logger, task

from src import train


@task(retries=2, retry_delay_seconds=5)
def validate_data() -> int:
    logger = get_run_logger()
    df = pd.read_csv(train.DATA)
    if train.TARGET not in df.columns:
        raise ValueError(f"Colonne cible absente : {train.TARGET}")
    if df[train.TARGET].isna().any():
        raise ValueError("Valeurs manquantes dans la cible")
    logger.info("%d lignes, taux de fraude %.2f %%", len(df), 100 * df[train.TARGET].mean())
    return len(df)


@task
def train_models():
    train.main()


@task
def export_model():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model("models:/fraudguard@production")
    shutil.rmtree("model", ignore_errors=True)
    mlflow.sklearn.save_model(model, "model", skops_trusted_types=train.TRUSTED_TYPES)


@flow(name="fraudguard-pipeline", log_prints=True)
def pipeline():
    n = validate_data()
    t = train_models(wait_for=[n])
    export_model(wait_for=[t])


if __name__ == "__main__":
    pipeline()
