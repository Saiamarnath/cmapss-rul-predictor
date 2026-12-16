"""Data drift: compare each sensor's distribution with a reference (default FD002 vs FD001).

Example: python -m src.drift --data-dir data
"""

import argparse
import json

import pandas as pd
from scipy.stats import ks_2samp

from src.data import FEATURES, load_cmapss

ALPHA = 0.01  # chance of one false alarm across all features together
MIN_STATISTIC = 0.1  # ignore gaps that are statistically real but too small to matter


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Two-sample KS test per feature.

    The statistic is the largest gap between the two cumulative distributions, from 0 to 1.
    With ~20,000 rows almost any gap has a tiny p-value, so a minimum gap is required as well.
    """
    drifted = {}
    for name in FEATURES:
        result = ks_2samp(reference[name], current[name])
        if result.pvalue < ALPHA / len(FEATURES) and result.statistic > MIN_STATISTIC:
            drifted[name] = round(float(result.statistic), 3)
    return {"drifted_features": drifted, "drift_share": round(len(drifted) / len(FEATURES), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reference-fd", type=int, default=1)
    parser.add_argument("--current-fd", type=int, default=2)
    args = parser.parse_args()
    reference, _, _ = load_cmapss(args.data_dir, args.reference_fd)
    current, _, _ = load_cmapss(args.data_dir, args.current_fd)
    print(json.dumps(detect_drift(reference, current), indent=2))


if __name__ == "__main__":
    main()
