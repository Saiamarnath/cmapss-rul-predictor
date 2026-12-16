from types import SimpleNamespace

import mlflow.pyfunc
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.data import N_FEATURES, load_data, split_by_group
from src.serve import app


class FakeModel:
    metadata = SimpleNamespace(run_id="fake-run")

    def predict(self, batch):
        return np.zeros(len(batch))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "models:/fake@champion")
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: FakeModel())
    with TestClient(app) as test_client:
        yield test_client


def test_no_group_in_both_splits():
    _, _, groups = load_data()
    train, val = split_by_group(groups, 0.2, 42)
    assert set(groups[train]).isdisjoint(groups[val])


def test_predict_valid(client):
    response = client.post("/predict", json={"rows": [[1.0] * N_FEATURES] * 2})
    assert response.status_code == 200
    assert response.json()["predictions"] == [0.0, 0.0]


def test_predict_invalid(client):
    response = client.post("/predict", json={"rows": [[1.0] * (N_FEATURES + 1)]})
    assert response.status_code == 422
