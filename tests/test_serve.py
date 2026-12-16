from types import SimpleNamespace

import mlflow.pyfunc
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serve import app

VALID = [[0.5] * 24 for _ in range(50)]


class FakeModel:
    metadata = SimpleNamespace(run_id="fake-run")

    def predict(self, batch):
        assert batch.shape == (1, 50, 24)
        return np.array([42.0], dtype=np.float32)


@pytest.fixture
def client(monkeypatch):
    """The real app, with only the model download replaced."""
    monkeypatch.setenv("MODEL_URI", "models:/fake@champion")
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: FakeModel())
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_run_id"] == "fake-run"


def test_predict_valid(client):
    response = client.post("/predict", json={"sensors": VALID})
    assert response.status_code == 200
    assert response.json() == {"rul_cycles": 42.0, "model_run_id": "fake-run"}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"sensors": VALID[:49]},
        {"sensors": VALID[:49] + [[0.5] * 23]},
        {"sensors": VALID[:49] + [["hot"] * 24]},
    ],
    ids=["missing field", "49 timesteps", "23 sensors", "text value"],
)
def test_predict_invalid(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_predict_rejects_nan(client):
    raw = '{"sensors": [' + ",".join(["[" + ",".join(["NaN"] * 24) + "]"] * 50) + "]}"
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_metrics_count_requests(client):
    client.post("/predict", json={"sensors": VALID})
    text = client.get("/metrics").text
    assert 'ada_requests_total{path="/predict",status="200"}' in text
    assert 'ada_request_latency_seconds_bucket{le="0.005",path="/predict"}' in text
