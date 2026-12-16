"""Replace load_data() with your own source. Keep the group-aware split if rows are related."""

import numpy as np
from sklearn.model_selection import train_test_split

N_FEATURES = {{ cookiecutter.n_features }}


def load_data(n_rows: int = 500, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic stand-in: (features, target, group id). One group = one engine, user, machine."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, N_FEATURES))
    y = x.sum(axis=1) + rng.normal(scale=0.1, size=n_rows)
    return x, y, np.arange(n_rows) // 10


def split_by_group(groups: np.ndarray, val_split: float, seed: int):
    """Boolean masks (train, val) that never put one group on both sides."""
    train_ids, val_ids = train_test_split(np.unique(groups), test_size=val_split, random_state=seed)
    return np.isin(groups, train_ids), np.isin(groups, val_ids)
