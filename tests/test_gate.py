from types import SimpleNamespace

import pytest
from mlflow.exceptions import MlflowException

from src.gate import SAME_DATA_PARAMS, beats_champion, run_gate


class FakeClient:
    """In-memory registry: alias -> version, version -> run data."""

    def __init__(self, aliases, rmse, params=None):
        self.aliases, self.rmse, self.params = dict(aliases), rmse, params or {}

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException("alias not found", error_code=3002)  # RESOURCE_DOES_NOT_EXIST
        version = self.aliases[alias]
        return SimpleNamespace(version=version, run_id=version)

    def get_run(self, run_id):
        params = dict.fromkeys(SAME_DATA_PARAMS, "same") | self.params.get(run_id, {})
        data = SimpleNamespace(metrics={"val_rmse": self.rmse[run_id]}, params=params)
        return SimpleNamespace(data=data)

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name, alias):
        del self.aliases[alias]


@pytest.mark.parametrize(
    ("challenger", "champion", "expected"),
    [(50.0, None, True), (9.8, 10.0, True), (9.81, 10.0, False), (11.0, 10.0, False)],
)
def test_two_percent_margin(challenger, champion, expected):
    assert beats_champion(challenger, champion) is expected


def test_first_model_is_promoted():
    client = FakeClient({"challenger": "1"}, {"1": 15.0})
    assert run_gate(client) is True
    assert client.aliases == {"champion": "1"}


def test_weaker_challenger_leaves_champion_alone():
    client = FakeClient({"champion": "1", "challenger": "2"}, {"1": 10.0, "2": 9.9})
    assert run_gate(client) is False
    assert client.aliases["champion"] == "1"


def test_refuses_to_compare_models_from_different_datasets():
    client = FakeClient(
        {"champion": "1", "challenger": "2"}, {"1": 10.0, "2": 5.0}, {"2": {"fd": "2"}}
    )
    with pytest.raises(SystemExit, match="Not comparable"):
        run_gate(client)
