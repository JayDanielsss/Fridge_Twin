import numpy as np
import pandas as pd
import pytest

from fridge_twin.labels.detect import Params, detect
from tests.synthetic import add_blip, add_boiloff, add_top_up, hold_frame


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


def test_known_top_up_is_detected_as_top_up():
    f = add_top_up(hold_frame(), "2024-06-17 01:23", minutes=18, nose_from=31.0)
    res = detect(f)
    assert len(res.fills) == 1
    fill = res.fills.iloc[0]
    assert fill.type == "top_up"
    assert fill.start == T("2024-06-17 01:23")
    assert fill.end == T("2024-06-17 01:40")
    assert fill.nose_start_pct == pytest.approx(31.0, abs=1.5)
    assert fill.nose_end_pct == pytest.approx(100.0)
    assert fill.max_run_turns == 3.0
    assert fill.reached_target == "heatex_bottom"
    assert not fill.overshoot


def test_run_valve_blip_is_not_a_fill_and_has_a_reason():
    f = add_blip(hold_frame(), "2024-06-17 02:00", minutes=1, turns=0.9)
    res = detect(f)
    assert res.fills.empty
    assert len(res.non_fills) == 1
    nf = res.non_fills.iloc[0]
    assert nf.kind == "blip"
    assert "no liquid" in nf.reason


def test_long_opening_without_liquid_is_a_fill_stall():
    f = add_blip(hold_frame(), "2024-06-17 02:00", minutes=20, turns=3.0)
    res = detect(f)
    assert res.fills.empty
    assert res.non_fills.iloc[0].kind == "stall"


def test_top_up_reaching_heatex_top_is_an_overshoot():
    f = add_top_up(hold_frame(), "2024-06-17 01:23", overshoot=True)
    fill = detect(f).fills.iloc[0]
    assert fill.reached_target == "heatex_top"
    assert fill.overshoot


def test_boiloff_is_a_mode_not_a_fill_and_the_refill_is_a_cold_fill():
    f = add_boiloff(hold_frame(hours=8), "2024-06-17 02:00", hours=3)
    res = detect(f)
    assert len(res.boiloff) == 1
    bo = res.boiloff.iloc[0]
    assert bo.start == T("2024-06-17 02:00")
    assert bo.end == T("2024-06-17 04:59")
    assert bo.nose_dry_start == T("2024-06-17 01:00")
    assert len(res.fills) == 1
    fill = res.fills.iloc[0]
    assert fill.start == T("2024-06-17 05:00")
    assert fill.type == "cold_fill"
    assert fill.reached_target == "heatex_top"
    assert not fill.overshoot          # a cold fill reaching Heat-Ex Top is by design
    assert bo.refilled_at == fill.start
    assert fill.start <= bo.nose_dry_end <= fill.end


def test_production_feed_is_not_a_fill():
    f = hold_frame()
    win = f.loc[T("2024-06-17 01:00"):T("2024-06-17 03:59")].index
    f.loc[win, "rv"] = 0.5
    f.loc[win, "pump"] = "boosters"
    f.loc[win, "nose"] = 100.0
    res = detect(f)
    assert res.fills.empty
    assert res.non_fills.iloc[0].kind == "production_feed"


def _production(f, start="2024-06-17 01:00", end="2024-06-17 03:59"):
    win = f.loc[T(start):T(end)].index
    f.loc[win, "rv"] = 0.5
    f.loc[win, "pump"] = "boosters"
    f.loc[win, "nose"] = 100.0
    f.loc[win, "ap_top"] = 1495.0
    f.loc[win, "hx_bot"] = 1450.0
    return f


def test_production_kick_is_not_a_fill():
    """Jun 13 2024 16:50 / 17:25: on top of the 0.5-turn feed, the run valve is kicked to 3 turns for
    ~2 min after Heat-Ex Bottom goes dry; it comes back wet. Excluded from fills for now."""
    f = _production(hold_frame())
    f.loc[T("2024-06-17 02:00"):T("2024-06-17 02:03"), "hx_bot"] = 1240.0
    f.loc[T("2024-06-17 02:02"):T("2024-06-17 02:03"), "rv"] = 3.0
    res = detect(f)
    assert res.fills.empty
    kick = res.non_fills[res.non_fills.kind == "production_kick"]
    assert len(kick) == 1 and kick.iloc[0].start == T("2024-06-17 02:02")
    assert "production kick" in kick.iloc[0].reason


def test_longer_production_opening_that_fills_the_nose_is_still_a_fill():
    f = _production(hold_frame())
    win = f.loc[T("2024-06-17 02:00"):T("2024-06-17 02:17")].index
    f.loc[win, "rv"] = 3.0
    f.loc[win, "nose"] = np.minimum(100.0, np.linspace(40.0, 130.0, len(win)))
    f.loc[T("2024-06-17 01:30"):T("2024-06-17 01:59"), "nose"] = 40.0
    res = detect(f)
    assert len(res.fills) == 1 and res.fills.iloc[0]["mode"] == "production"


def test_params_are_overridable():
    f = add_blip(hold_frame(), "2024-06-17 02:00", minutes=1, turns=0.9)
    assert detect(f, Params(open_turns=1.0)).non_fills.empty


def test_a_production_kick_inside_the_feed_splits_the_feed_interval():
    f = hold_frame(hours=4)
    f["pump"] = "boosters"
    f["nose"] = 100.0
    f["rv"] = 0.6                                   # continuous feed
    k = pd.Timestamp("2024-06-17 02:00").tz_localize("America/Chicago")
    f.loc[k:k + pd.Timedelta(minutes=1), "rv"] = 2.5   # kick
    nf = detect(f).non_fills.sort_values("start")
    assert (nf.start.iloc[1:].to_numpy() > nf.end.iloc[:-1].to_numpy()).all()
    assert list(nf.kind) == ["production_feed", "production_kick", "production_feed"]
