"""The grey-box twin on the real training data (outputs/dataset, read-only; train split only, never L08)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fridge_twin.env import OBS_CHANNELS
from fridge_twin.greybox.__main__ import main

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "outputs" / "dataset"

pytestmark = pytest.mark.skipif(not (DATASET / "train.parquet").exists(), reason="outputs/dataset not built")


def test_replay_cli_runs_end_to_end_on_one_l06_episode(tmp_path):
    assert main(["replay", "--episodes", "E002", "--dataset", str(DATASET), "--out", str(tmp_path)]) == 0
    t = pd.read_parquet(tmp_path / "replay" / "E002.parquet")
    for c in OBS_CHANNELS:
        assert f"rec__{c}" in t and f"twin__{c}" in t
    assert {"x__m_sep_kg", "x__v_col_l", "x__t_bath_k", "lhe_drawn_l"} <= set(t)
    assert len(t) > 100 and np.isfinite(t["twin__obs__nose_lhe_pct"]).all()
    assert (t["lhe_drawn_l"] >= 0).all()
    assert (tmp_path / "replay" / "summary.csv").exists()


def test_replay_cli_refuses_test_split_episodes(tmp_path):
    with pytest.raises(SystemExit):
        main(["replay", "--episodes", "E999", "--dataset", str(DATASET), "--out", str(tmp_path)])
