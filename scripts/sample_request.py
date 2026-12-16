"""Send one real FD001 test engine to the API and compare with its true RUL.

Example: python scripts/sample_request.py --data-dir data --engine 20
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # so `src` imports from the repo root

from src.data import last_windows, load_cmapss  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="data")
parser.add_argument("--engine", type=int, default=20)
parser.add_argument("--url", default="http://localhost:8000")
args = parser.parse_args()

_, test, rul = load_cmapss(args.data_dir, 1)
window = last_windows(test[test["id"] == args.engine])[0]
request = urllib.request.Request(
    f"{args.url}/predict",
    data=json.dumps({"sensors": window.tolist()}).encode(),
    headers={"Content-Type": "application/json"},
)
print("true RUL :", rul["RUL"][args.engine - 1], "(model output is capped near 100)")
print("response :", urllib.request.urlopen(request).read().decode())
