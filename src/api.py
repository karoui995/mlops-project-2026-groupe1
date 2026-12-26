import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/fraudguard@production")
THRESHOLD = float(os.getenv("THRESHOLD", "0.15"))

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(MODEL_URI)
    state["model"] = model
    state["columns"] = list(model.feature_names_in_)
    yield
    state.clear()


app = FastAPI(title="FraudGuard API", version="1.0.0", lifespan=lifespan)


class Claim(BaseModel):
    features: dict[str, str | int | float] = Field(
        ..., description="Caractéristiques du sinistre (nom de colonne -> valeur)"
    )


class Prediction(BaseModel):
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(claim: Claim):
    missing = [c for c in state["columns"] if c not in claim.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Champs manquants : {missing}")
    df = pd.DataFrame([claim.features])[state["columns"]]
    proba = float(state["model"].predict_proba(df)[0, 1])
    return Prediction(
        fraud_probability=proba, is_fraud=proba >= THRESHOLD, threshold=THRESHOLD
    )