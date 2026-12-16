import numpy as np
import pandas as pd

from src.data import FEATURES
from src.drift import detect_drift


def sample(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(2000, len(FEATURES))), columns=FEATURES)


def test_same_distribution_is_not_drift():
    assert detect_drift(sample(0), sample(1)) == {"drifted_features": {}, "drift_share": 0.0}


def test_only_the_shifted_sensor_is_reported():
    current = sample(1)
    current["s4"] += 1.0
    result = detect_drift(sample(0), current)
    assert list(result["drifted_features"]) == ["s4"]
    assert result["drift_share"] == round(1 / 24, 3)
