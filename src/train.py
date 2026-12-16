"""Train on one CMAPSS sub-dataset, log to MLflow, register as ada-rul@challenger.

Example: python -m src.train --data-dir data --fd 1 --epochs 35
"""

import argparse
import tempfile
from dataclasses import asdict

import mlflow
import numpy as np
import torch
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec
from torch.utils.data import DataLoader, TensorDataset

from src.data import (
    FEATURES,
    WINDOW_SIZE,
    Preprocessor,
    add_train_rul,
    last_windows,
    load_cmapss,
    make_windows,
    split_by_engine,
)
from src.mlflow_model import RULPyfunc
from src.model import MS_TCT_Condition, PipelineConfig, TorchRULModel

MODEL_NAME = "ada-rul"
SIGNATURE = ModelSignature(
    inputs=Schema([TensorSpec(np.dtype("float64"), (-1, WINDOW_SIZE, len(FEATURES)))]),
    outputs=Schema([TensorSpec(np.dtype("float32"), (-1,))]),
)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def cmapss_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA's asymmetric score, lower is better.

    Late predictions (too much life left) cost more than early ones, because they are unsafe.
    """
    error = y_pred - y_true
    return float(np.sum(np.where(error < 0, np.exp(-error / 13), np.exp(error / 10)) - 1))


def train_one_epoch(net, loader, optimizer, loss_fn, device) -> float:
    net.train()
    losses = []
    for x, condition, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(net(x.to(device), condition.to(device)), y.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--fd", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    cfg = PipelineConfig(window_size=WINDOW_SIZE, epochs=args.epochs, lr=args.lr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.random_state)

    # Split first, then fit the preprocessor on training engines only.
    raw_train, raw_test, test_rul = load_cmapss(args.data_dir, args.fd)
    labelled = add_train_rul(raw_train, cfg.rul_threshold)
    train_df, val_df = split_by_engine(labelled, cfg.val_split, cfg.random_state)
    prep = Preprocessor(cfg.n_clusters).fit(train_df)

    x_train, y_train = make_windows(train_df)
    x_val, y_val = make_windows(val_df)
    x_test = last_windows(raw_test)
    y_test = test_rul["RUL"].clip(upper=cfg.rul_threshold).to_numpy()

    x_scaled, condition = prep.transform_windows(x_train)
    train_set = TensorDataset(
        torch.tensor(x_scaled, dtype=torch.float32),
        torch.tensor(condition, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)

    net = MS_TCT_Condition(len(FEATURES), cfg).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    mlflow.set_experiment("ada-rul")
    with mlflow.start_run():
        mlflow.log_params({"fd": args.fd, **asdict(cfg)})
        for epoch in range(cfg.epochs):
            loss = train_one_epoch(net, loader, optimizer, torch.nn.SmoothL1Loss(), device)
            mlflow.log_metric("train_loss", loss, step=epoch)
            print(f"epoch {epoch + 1}/{cfg.epochs}  train_loss={loss:.3f}", flush=True)

        # Evaluate through the same predict() that serving uses.
        model = TorchRULModel(net.cpu(), prep, cfg)
        test_pred = model.predict(x_test)
        metrics = {
            "val_rmse": rmse(y_val, model.predict(x_val)),
            "test_rmse": rmse(y_test, test_pred),
            "test_cmapss_score": cmapss_score(y_test, test_pred),
        }
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as model_dir:
            model.save(model_dir)
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=RULPyfunc(),
                artifacts={"model_dir": model_dir},
                signature=SIGNATURE,
                input_example=x_val[:1],
                pip_requirements="requirements-serve.txt",
                registered_model_name=MODEL_NAME,
            )

    version = info.registered_model_version
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", version)
    print(f"registered {MODEL_NAME} v{version} as @challenger: {metrics}")


if __name__ == "__main__":
    main()
