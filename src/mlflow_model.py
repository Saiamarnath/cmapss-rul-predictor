"""MLflow pyfunc wrapper. Separate from model.py so the Streamlit app needs no MLflow.

train.py logs this file by path ("models from code"), so MLflow stores it as source and runs it
on load. Pickling the class instead could break between Python versions.
"""

import mlflow.pyfunc
import numpy as np
from mlflow.models import set_model

from src.model import RULModel, TorchRULModel


class RULPyfunc(mlflow.pyfunc.PythonModel):
    """Gives any RULModel the generic MLflow predict() that serve.py calls."""

    def load_context(self, context) -> None:
        self.model: RULModel = TorchRULModel()
        self.model.load(context.artifacts["model_dir"])

    def predict(self, context, model_input: np.ndarray, params=None) -> np.ndarray:
        return self.model.predict(model_input)


set_model(RULPyfunc())  # tells MLflow which object in this file is the model
