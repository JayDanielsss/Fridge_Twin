"""Heat-Ex Bottom wet threshold that follows the bath temperature (fridge_twin/labels/wet.py)."""

import numpy as np
import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.dataset.vapour import its90_p
from fridge_twin.labels.detect import detect
from fridge_twin.labels.wet import HX_BOT_THRESHOLD, bath_t, fit_hx_bot_threshold, hx_bot_threshold
from tests.synthetic import CENTRAL, hold_frame

P_1K4, P_4K0 = float(its90_p(1.4)), float(its90_p(4.0))


def T(s):
    return pd.Timestamp(s).tz_localize(CENTRAL)


def full_nose_top_up(p_torr, hx_bot_wet_reading, start="2024-06-17 01:00", minutes=8):
    """A top-up with the nose probe already at 100 %: only Heat-Ex Bottom can show that liquid arrived."""
    f = hold_frame()
    f["nose"] = 100.0
    f["ap_top"] = 1460.0
    f["p_fridge"] = p_torr
    s = T(start)
    win = f.loc[s:s + pd.Timedelta(minutes=minutes - 1)].index
    f.loc[win, "rv"] = 3.0
    f.loc[win[-4]:, "hx_bot"] = hx_bot_wet_reading
    return f


def test_threshold_falls_with_bath_temperature():
    t = pd.Series([1.125, 2.0, 4.125, 5.0])
    thr = hx_bot_threshold(t, fallback_ohm=1400.0)
    assert thr.iloc[0] == HX_BOT_THRESHOLD.iloc[0]
    assert HX_BOT_THRESHOLD.loc[2.125] < thr.iloc[1] < HX_BOT_THRESHOLD.loc[1.875]   # linear between bins
    assert thr.iloc[2] == thr.iloc[3] == HX_BOT_THRESHOLD.iloc[-1]                     # flat beyond the table
    assert HX_BOT_THRESHOLD.is_monotonic_decreasing


def test_unknown_bath_temperature_uses_the_fallback():
    assert hx_bot_threshold(pd.Series([np.nan]), fallback_ohm=1400.0).iloc[0] == 1400.0


def test_bath_t_reads_fridge_100_below_its_switch_point():
    f = pd.DataFrame({"p_fridge": [600.0, 20.0], "p100": [125.23, 2.1]})
    t = bath_t(f)
    assert t.iloc[0] == pytest.approx(3.98, abs=0.02)      # Fridge/100 saturated -> Fridge/1000
    assert t.iloc[1] == pytest.approx(1.40, abs=0.02)      # Fridge/100 in range -> it wins


def test_top_up_at_4k_reaches_heatex_bottom_below_1400_ohm():
    # wet Heat-Ex Bottom at 4 K reads ~1265-1285 ohm (ECL #5886); a fixed 1400 ohm missed this fill
    res = detect(full_nose_top_up(P_4K0, 1275.0))
    assert len(res.fills) == 1
    assert res.fills.iloc[0].reached_target == "heatex_bottom"


def test_same_reading_at_1k4_is_dry():
    # at 1.4 K a just-uncovered Heat-Ex Bottom reads ~1240-1280 ohm: not liquid
    res = detect(full_nose_top_up(P_1K4, 1275.0))
    assert res.fills.empty
    assert res.non_fills.iloc[0].kind == "no_response"


def test_without_bath_temperature_the_fixed_threshold_applies():
    assert detect(full_nose_top_up(np.nan, 1275.0)).fills.empty
    assert len(detect(full_nose_top_up(np.nan, 1420.0)).fills) == 1


try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None


@pytest.mark.skipif(ROOT is None, reason="Data_Analaysis store not available")
def test_table_is_reproduced_from_the_train_split(real_dataset):
    _, paths = real_dataset
    tr = pd.read_parquet(paths["train"])
    d = tr[tr["lbl__mode"].isin(["hold", "production", "boiloff"])]
    fit = fit_hx_bot_threshold(d["obs__heat_ex_bottom_ohm"], d["der__fridge_t_k"])
    assert list(fit.index) == pytest.approx(list(HX_BOT_THRESHOLD.index))
    assert np.abs(fit.to_numpy() - HX_BOT_THRESHOLD.to_numpy()).max() <= 1.0
