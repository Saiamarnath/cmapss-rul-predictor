"""MLflow pyfunc wrapper.

Pass an instance of the class to log_model, not this file's path: MLflow stores that path as is, and
a model logged on Windows then fails to load in the Linux container.
"""

import mlflow.pyfunc

from src.model import BaselineModel


class Wrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        self.model = BaselineModel()
        self.model.load(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)
