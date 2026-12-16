"""CMAPSS loading, engine-level splitting, scaling and windowing."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OP_COLUMNS = [f"op{i}" for i in range(1, 4)]
# The input contract: every timestep has these 24 values in this order.
FEATURES = OP_COLUMNS + [f"s{i}" for i in range(1, 22)]
COLUMN_NAMES = ["id", "cycle"] + FEATURES
WINDOW_SIZE = 50


def load_cmapss(data_path: str, fd: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load (train, test, true test RUL) for one sub-dataset, FD001 to FD004."""
    root = Path(data_path)
    train = pd.read_csv(root / f"train_FD00{fd}.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    test = pd.read_csv(root / f"test_FD00{fd}.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    rul = pd.read_csv(root / f"RUL_FD00{fd}.txt", sep=r"\s+", header=None, names=["RUL"])
    return train, test, rul


def add_train_rul(df: pd.DataFrame, threshold: int = 100) -> pd.DataFrame:
    """RUL = cycles left until the engine's last cycle, capped at `threshold`."""
    last_cycle = df.groupby("id")["cycle"].transform("max")
    return df.assign(RUL=(last_cycle - df["cycle"]).clip(upper=threshold))


def split_by_engine(
    df: pd.DataFrame, val_split: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole engines. Splitting rows would put one engine's windows on both sides."""
    train_ids, val_ids = train_test_split(df["id"].unique(), test_size=val_split, random_state=seed)
    return df[df["id"].isin(train_ids)], df[df["id"].isin(val_ids)]


def apply_condition_cluster(df: pd.DataFrame, kmeans: KMeans) -> pd.DataFrame:
    """Label each row with its operating condition (altitude / speed / throttle regime)."""
    return df.assign(condition=kmeans.predict(df[OP_COLUMNS]))


def apply_condition_scalers(
    df: pd.DataFrame, features: list[str], scalers: dict[int, StandardScaler]
) -> pd.DataFrame:
    """Scale each row with the scaler of its own operating condition."""
    df = df.astype({name: float for name in features})
    for condition, scaler in scalers.items():
        rows = df["condition"] == condition
        if rows.any():
            df.loc[rows, features] = scaler.transform(df.loc[rows, features])
    return df


@dataclass
class Preprocessor:
    """Condition clustering + per-condition scaling, saved and shipped with the model."""

    n_clusters: int = 6
    kmeans: KMeans | None = None
    scalers: dict[int, StandardScaler] = field(default_factory=dict)

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        """Call with training engines only, otherwise validation statistics leak in."""
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(train_df[OP_COLUMNS])
        labelled = apply_condition_cluster(train_df, self.kmeans)
        self.scalers = {
            condition: StandardScaler().fit(rows[FEATURES].astype(float))
            for condition, rows in labelled.groupby("condition")
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        labelled = apply_condition_cluster(df, self.kmeans)
        return apply_condition_scalers(labelled, FEATURES, self.scalers)

    def transform_windows(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw windows (n, time, 24) -> (scaled windows, condition at each last timestep)."""
        n, time, n_features = windows.shape
        rows = pd.DataFrame(windows.reshape(-1, n_features), columns=FEATURES)
        scaled = self.transform(rows)
        x = scaled[FEATURES].to_numpy().reshape(n, time, n_features)
        condition = scaled["condition"].to_numpy().reshape(n, time)[:, -1]
        return x, condition


def make_windows(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Slide over each engine separately. The target is the RUL at the window's last cycle."""
    x, y = [], []
    for _, engine in df.groupby("id"):
        values, rul = engine[FEATURES].to_numpy(float), engine["RUL"].to_numpy(float)
        for end in range(window_size, len(engine) + 1):
            x.append(values[end - window_size : end])
            y.append(rul[end - 1])
    return np.array(x), np.array(y)


def last_windows(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> np.ndarray:
    """The final window of every engine, used for the official test set.

    Some test engines have fewer than `window_size` cycles: repeat their first row in front.
    """
    windows = []
    for _, engine in df.groupby("id"):
        values = engine[FEATURES].to_numpy(float)[-window_size:]
        missing = window_size - len(values)
        windows.append(np.pad(values, ((missing, 0), (0, 0)), mode="edge"))
    return np.array(windows)
