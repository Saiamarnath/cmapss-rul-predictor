import numpy as np
import pandas as pd
import pytest

from src.data import (
    COLUMN_NAMES,
    FEATURES,
    Preprocessor,
    add_train_rul,
    last_windows,
    make_windows,
    split_by_engine,
)

LIFETIMES = [60, 70, 80, 55, 90, 65, 75, 85, 58, 62]


@pytest.fixture
def engines() -> pd.DataFrame:
    """Ten fake engines in CMAPSS format, each run for a different number of cycles."""
    rng = np.random.default_rng(0)
    frames = []
    for engine_id, cycles in enumerate(LIFETIMES, start=1):
        frame = pd.DataFrame(rng.normal(size=(cycles, len(FEATURES))), columns=FEATURES)
        frame.insert(0, "cycle", np.arange(1, cycles + 1))
        frame.insert(0, "id", engine_id)
        frames.append(frame)
    return add_train_rul(pd.concat(frames, ignore_index=True)[COLUMN_NAMES])


def test_window_shapes(engines):
    x, y = make_windows(engines, window_size=50)
    expected = sum(cycles - 50 + 1 for cycles in LIFETIMES)
    assert x.shape == (expected, 50, 24)
    assert y.shape == (expected,)


def test_window_target_is_rul_at_its_last_cycle(engines):
    one_engine = engines[engines["id"] == 1]
    x, y = make_windows(one_engine, window_size=50)
    assert y[0] == 10  # engine 1 lives 60 cycles and the first window ends at cycle 50
    assert y[-1] == 0
    np.testing.assert_array_equal(x[-1], one_engine[FEATURES].to_numpy()[-50:])


def test_rul_is_capped():
    df = pd.DataFrame({"id": 1, "cycle": range(1, 201)})
    assert add_train_rul(df, threshold=100)["RUL"].max() == 100


def test_no_engine_in_both_splits(engines):
    train, val = split_by_engine(engines)
    assert set(train["id"]).isdisjoint(val["id"])
    assert len(train) + len(val) == len(engines)


def test_preprocessor_learns_from_train_engines_only(engines):
    train, val = split_by_engine(engines)
    prep = Preprocessor(n_clusters=1).fit(train)
    np.testing.assert_allclose(prep.scalers[0].mean_, train[FEATURES].mean())


def test_window_and_dataframe_transforms_agree(engines):
    """Training and serving must scale the same numbers the same way."""
    prep = Preprocessor(n_clusters=2).fit(engines)
    raw, _ = make_windows(engines)
    expected, _ = make_windows(prep.transform(engines))
    scaled, condition = prep.transform_windows(raw)
    np.testing.assert_allclose(scaled, expected)
    assert condition.shape == (len(raw),)


def test_short_test_engine_is_padded(engines):
    short = engines[engines["id"] == 1].head(30)
    window = last_windows(short)[0]
    assert window.shape == (50, 24)
    np.testing.assert_array_equal(window[0], window[20])  # 20 copies, then the real first row
