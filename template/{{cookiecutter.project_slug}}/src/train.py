"""Train, log to MLflow, register as @challenger. Run: python -m src.train"""

import tempfile

import mlflow
import numpy as np
from mlflow.models import infer_signature

from src.data import load_data, split_by_group
from src.mlflow_model import Wrapper
from src.model import BaselineModel

MODEL_NAME = "{{ cookiecutter.model_name }}"
PARAMS = {"val_split": 0.2, "random_state": 42}


def main() -> None:
    x, y, groups = load_data()
    train, val = split_by_group(groups, PARAMS["val_split"], PARAMS["random_state"])
    model = BaselineModel()
    model.fit(x[train], y[train])
    pred = model.predict(x[val])
    val_rmse = float(np.sqrt(np.mean((pred - y[val]) ** 2)))

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(), tempfile.TemporaryDirectory() as model_dir:
        mlflow.log_params(PARAMS)
        mlflow.log_metric("val_rmse", val_rmse)
        model.save(model_dir)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=Wrapper(),
            artifacts={"model_dir": model_dir},
            signature=infer_signature(x[val], pred),
            pip_requirements="requirements-serve.txt",
            registered_model_name=MODEL_NAME,
        )
    version = info.registered_model_version
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", version)
    print(f"registered {MODEL_NAME} v{version} as @challenger, val_rmse={val_rmse:.3f}")


if __name__ == "__main__":
    main()
