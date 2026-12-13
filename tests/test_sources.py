import numpy as np
import pandas as pd
import pytest

from fridge_twin import sources as S

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None

pytestmark = pytest.mark.skipif(ROOT is None, reason="Data_Analaysis store not available")


def test_te_periods_in_l06_l08():
    te = S.te_periods(ROOT)
    assert {"start", "end", "confidence", "evidence"} <= set(te.columns)
    inside = te[(te.start >= S.central("2024-06-05")) & (te.start < S.central("2024-07-09"))]
    assert len(inside) == 8
    assert (inside.end > inside.start).all()


def test_missing_pol_month_gives_nan_frame():
    f = S.minute_frame(ROOT, "2024-08-01", "2024-08-01 01:00", {"pol/Polarization": "pol"},
                       kind="pol", missing_ok=True)
    assert len(f) == 61 and f["pol"].isna().all()


def test_pol_channel_reads():
    f = S.minute_frame(ROOT, "2024-06-12", "2024-06-13", {"pol/Polarization": "pol"}, kind="pol")
    assert f["pol"].notna().sum() > 100


def test_target_loads_carry_insert():
    ld = S.target_loads(ROOT, ["L06", "L07"])
    assert ld.set_index("load_id").loc["L06", "insert"] == "calibration"
    assert ld.set_index("load_id").loc["L07", "top_cup"] == "NH3"
