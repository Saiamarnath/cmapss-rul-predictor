"""Promotion gate: challenger becomes champion only if it is clearly better.

python -m src.gate                  compare and maybe promote (exit code 1 = not promoted)
python -m src.gate --rollback-to 1  point the champion alias at version 1, no questions asked
"""

import argparse
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "ada-rul"
MARGIN = 0.02
# Validation RMSE is only comparable when these match: they define the validation windows.
SAME_DATA_PARAMS = ["fd", "val_split", "random_state", "window_size", "rul_threshold"]


def beats_champion(challenger: float, champion: float | None, margin: float = MARGIN) -> bool:
    """True if there is no champion yet, or the challenger's RMSE is at least 2% lower."""
    return champion is None or challenger <= champion * (1 - margin)


def get_by_alias(client: MlflowClient, alias: str):
    """Return (model version, its training run), or (None, None) if the alias is not set."""
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as error:
        # A missing alias is expected; "server is down" is not, so let anything else raise.
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None, None
        raise
    return version, client.get_run(version.run_id)


def run_gate(client: MlflowClient) -> bool:
    challenger, challenger_run = get_by_alias(client, "challenger")
    champion, champion_run = get_by_alias(client, "champion")
    if challenger is None:
        sys.exit("No challenger. Run src.train first.")

    new_rmse = challenger_run.data.metrics["val_rmse"]
    old_rmse = None
    if champion:
        for name in SAME_DATA_PARAMS:
            new, old = challenger_run.data.params[name], champion_run.data.params[name]
            if new != old:
                sys.exit(f"Not comparable: {name} is {new} for challenger, {old} for champion.")
        old_rmse = champion_run.data.metrics["val_rmse"]

    print(f"challenger v{challenger.version}: val_rmse={new_rmse:.3f}")
    print(f"champion   v{champion.version}: val_rmse={old_rmse:.3f}" if champion else "no champion")

    if not beats_champion(new_rmse, old_rmse):
        print(f"REJECTED: needs val_rmse <= {old_rmse * (1 - MARGIN):.3f}")
        return False
    client.set_registered_model_alias(MODEL_NAME, "champion", challenger.version)
    client.delete_registered_model_alias(MODEL_NAME, "challenger")
    print(f"PROMOTED: v{challenger.version} is now @champion")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback-to", metavar="VERSION")
    args = parser.parse_args()
    client = MlflowClient()
    if args.rollback_to:
        client.set_registered_model_alias(MODEL_NAME, "champion", args.rollback_to)
        print(f"v{args.rollback_to} is now @champion")
    elif not run_gate(client):
        sys.exit(1)


if __name__ == "__main__":
    main()
