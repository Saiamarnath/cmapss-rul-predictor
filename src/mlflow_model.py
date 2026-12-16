"""MLflow pyfunc wrapper. Separate from model.py so the Streamlit app needs no MLflow.

Pass an instance of the class to log_model, not this file's path: MLflow stores that path as is, and
a model logged on Windows then fails to load in the Linux container.
"""

import mlflow.pyfunc
import numpy as np

from src.model import RULModel, TorchRULModel


class RULPyfunc(mlflow.pyfunc.PythonModel):
    """Gives any RULModel the generic MLflow predict() that serve.py calls."""

    def load_context(self, context) -> None:
        self.model: RULModel = TorchRULModel()
        self.model.load(context.artifacts["model_dir"])

    def predict(self, context, model_input: np.ndarray, params=None) -> np.ndarray:
        return self.model.predict(model_input)
