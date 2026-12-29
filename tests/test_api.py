import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import api


@pytest.fixture
def client(monkeypatch):
    X = pd.DataFrame({"Make": ["Honda", "Toyota", "Honda", "Toyota"], "Age": [20, 30, 40, 50]})
    y = [0, 1, 0, 1]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Make"])], remainder="passthrough"
    )
    model = Pipeline([("pre", pre), ("clf", LogisticRegression())]).fit(X, y)
    monkeypatch.setattr(api.mlflow.sklearn, "load_model", lambda uri: model)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict", json={"features": {"Make": "Honda", "Age": 35}})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert isinstance(body["is_fraud"], bool)


def test_predict_missing_field(client):
    r = client.post("/predict", json={"features": {"Make": "Honda"}})
    assert r.status_code == 422


def test_predict_bad_payload(client):
    r = client.post("/predict", json={"wrong": 1})
    assert r.status_code == 422
