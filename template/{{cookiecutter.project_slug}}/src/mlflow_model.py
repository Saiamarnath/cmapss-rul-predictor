"""MLflow pyfunc wrapper, logged by path from train.py ("models from code")."""

import mlflow.pyfunc
from mlflow.models import set_model

from src.model import BaselineModel


class Wrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        self.model = BaselineModel()
        self.model.load(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)


set_model(Wrapper())
