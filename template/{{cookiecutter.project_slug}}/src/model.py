"""Model interface plus a baseline. Swap the baseline; keep load() and predict()."""

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class BaseModel(ABC):
    @abstractmethod
    def load(self, path: str) -> None: ...

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray: ...


class BaselineModel(BaseModel):
    def __init__(self):
        self.pipeline = make_pipeline(StandardScaler(), Ridge())

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.pipeline.fit(x, y)

    def save(self, path: str) -> None:
        (Path(path) / "model.pkl").write_bytes(pickle.dumps(self.pipeline))

    def load(self, path: str) -> None:
        self.pipeline = pickle.loads((Path(path) / "model.pkl").read_bytes())

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(x)
