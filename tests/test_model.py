import numpy as np
import pandas as pd
import pytest
import torch

from src.data import FEATURES, WINDOW_SIZE, Preprocessor
from src.model import MS_TCT_Condition, PipelineConfig, TorchRULModel
from src.train import cmapss_score


def test_save_load_gives_same_predictions(tmp_path):
    rng = np.random.default_rng(0)
    cfg = PipelineConfig(n_clusters=2)
    train_df = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    torch.manual_seed(0)
    model = TorchRULModel(
        MS_TCT_Condition(len(FEATURES), cfg), Preprocessor(cfg.n_clusters).fit(train_df), cfg
    )
    windows = rng.normal(size=(3, WINDOW_SIZE, len(FEATURES)))
    before = model.predict(windows)
    model.save(tmp_path)

    loaded = TorchRULModel()
    loaded.load(tmp_path)

    assert before.shape == (3,)
    assert (before >= 0).all()
    np.testing.assert_allclose(loaded.predict(windows), before, rtol=1e-5)


def test_cmapss_score_punishes_late_predictions_more():
    truth = np.array([50.0])
    assert cmapss_score(truth, truth) == 0
    late, early = cmapss_score(truth, truth + 10), cmapss_score(truth, truth - 10)
    assert late == pytest.approx(np.e - 1)
    assert late > early
