import numpy as np
import pandas as pd
import pytest

from fridge_twin.labels.detect import Params, detect
from tests.synthetic import add_blip, add_boiloff, add_top_up, add_vapour_cooling_then_fill, hold_frame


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
    assert not fill.overfill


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


def test_top_up_reaching_heatex_top_is_an_overfill():
    f = add_top_up(hold_frame(), "2024-06-17 01:23", overfill=True)
    fill = detect(f).fills.iloc[0]
    assert fill.reached_target == "heatex_top"
    assert fill.overfill


def test_boiloff_is_a_mode_not_a_fill_and_the_next_fill_is_a_cold_fill():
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
    assert not fill.overfill          # a cold fill reaching Heat-Ex Top is by design
    assert bo.next_fill_at == fill.start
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


def test_vapour_cooling_before_a_fill_is_split_off_as_a_non_fill():
    # Jun 6 2024 (F001): run valve cracked 09:04-20:10 to cool a warm fridge with vapour, then the bypass
    # opened and the nose filled in ~14 min. Vapour cooling is not a fill (Jay, 2026-12-13).
    f = add_vapour_cooling_then_fill(hold_frame(hours=8), "2024-06-17 01:00", hours=5, fill_minutes=15)
    res = detect(f)
    assert len(res.fills) == 1
    fill = res.fills.iloc[0]
    assert fill.start == T("2024-06-17 06:00")
    assert fill.end == T("2024-06-17 06:14")
    assert fill.type == "cold_fill"
    assert fill.reached_target == "heatex_top"
    vc = res.non_fills[res.non_fills.kind == "vapour_cooling"]
    assert len(vc) == 1
    assert vc.iloc[0].start == T("2024-06-17 01:00")
    assert vc.iloc[0].end == T("2024-06-17 05:59")
    assert (res.minute_mode.loc[T("2024-06-17 03:00")]) == "vapour_cooling"
    assert (res.minute_mode.loc[T("2024-06-17 06:05")]) == "fill"


def test_a_fill_whose_liquid_arrives_late_after_a_wide_opening_is_not_split():
    # valve opened wide from the start: the wait for liquid is part of the fill
    f = add_top_up(hold_frame(), "2024-06-17 01:23", minutes=18, nose_from=31.0)
    f.loc[T("2024-06-17 01:23"):T("2024-06-17 01:30"), "nose"] = 31.0
    res = detect(f)
    assert res.fills.iloc[0].start == T("2024-06-17 01:23")
    assert not (res.non_fills.kind == "vapour_cooling").any()


def test_a_slow_lead_in_with_the_nose_already_full_is_not_vapour_cooling():
    # F064 (Jun 28 2024): valve cracked for ~90 min with the nose at 100 %, then opened wide
    f = add_top_up(hold_frame(), "2024-06-17 03:00", minutes=18, nose_from=100.0)
    f.loc[T("2024-06-17 01:30"):T("2024-06-17 02:59"), "rv"] = 0.6
    f.loc[T("2024-06-17 01:00"):T("2024-06-17 02:59"), "nose"] = 100.0
    f.loc[T("2024-06-17 01:00"):T("2024-06-17 02:59"), "ap_top"] = 1460.0
    res = detect(f)
    assert not (res.non_fills.kind == "vapour_cooling").any()
