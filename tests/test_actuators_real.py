"""Actuator characterization on the real raw files and the real train split (read-only, outputs into tmp)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.actuators import speeds
from fridge_twin.util import CENTRAL

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "outputs" / "dataset" / "train.parquet"

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None

pytestmark = pytest.mark.skipif(ROOT is None or not TRAIN.exists(),
                                reason="Data_Analaysis store or outputs/dataset/train.parquet not available")


@pytest.fixture(scope="module")
def raw():
    return S.raw_cryo(ROOT, "fridge_valve", "2024-06-17", "2024-06-17 23:59")


def test_raw_minute_means_match_store(raw):
    train = pd.read_parquet(TRAIN, columns=["act__rv_pos_turns"])["act__rv_pos_turns"]
    day = train[(train.index >= pd.Timestamp("2024-06-17", tz=CENTRAL)) & (train.index < pd.Timestamp("2024-06-18", tz=CENTRAL))]
    mean = raw["RV Pot"].resample("1min").mean()
    both = pd.concat([mean, day], axis=1, join="inner").dropna()
    assert len(both) > 1000
    assert (both.iloc[:, 0] - both.iloc[:, 1]).abs().median() < 0.02
    moving = both.index[raw["RV Pot"].resample("1min").std().reindex(both.index) > 0.05]
    assert len(moving) >= 3                                             # the median alone is blind on a flat day
    assert (both.loc[moving].iloc[:, 0] - both.loc[moving].iloc[:, 1]).abs().median() < 0.1


def test_jun17_rv_opening_speed(raw):
    m = speeds.valve_moves(raw, "Run Valve", "RV Pot", valve="rv")
    day17 = m[(m.direction == "open") & (m.d_turns > 2.0)]
    assert len(day17) >= 1
    assert 0.05 <= day17.speed_turns_s.iloc[0] <= 0.12
