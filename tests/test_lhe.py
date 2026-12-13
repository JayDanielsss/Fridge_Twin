import pandas as pd
import pytest

from fridge_twin.labels.lhe import LheParams, operator_draw
from tests.synthetic import add_top_up, hold_frame


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


def test_draw_is_the_level_drop_corrected_for_the_boiloff_trend():
    # the magnet falls 1 L/h on its own; the fill takes 6 L on top of that
    f = add_top_up(hold_frame(hours=6), "2024-06-17 02:00", minutes=18, draw_l=6.0)
    est = operator_draw(f["mag_l"], T("2024-06-17 02:00"), T("2024-06-17 02:17"))
    assert est.method == "trend_both_sides"
    assert est.litres == pytest.approx(6.0, abs=0.4)
    assert est.slope_pre_l_per_h == pytest.approx(-1.0, abs=0.1)


def test_magnet_fill_during_the_fridge_fill_makes_the_draw_unknown():
    f = add_top_up(hold_frame(hours=6), "2024-06-17 02:00", minutes=18, draw_l=6.0)
    mf = pd.DataFrame(dict(fill_id=["F1"], start=[T("2024-06-17 02:05")], end=[T("2024-06-17 02:40")]))
    est = operator_draw(f["mag_l"], T("2024-06-17 02:00"), T("2024-06-17 02:17"), magnet_fills=mf)
    assert pd.isna(est.litres)
    assert est.method == "magnet_fill_overlap"
    assert est.magnet_fill_ids == "F1"


def test_magnet_fill_before_the_fridge_fill_is_kept_out_of_the_fit():
    f = add_top_up(hold_frame(hours=6), "2024-06-17 03:00", minutes=18, draw_l=6.0)
    # a magnet fill 30 min before: +40 L step
    f.loc[T("2024-06-17 02:20"):, "mag_l"] += 40.0
    mf = pd.DataFrame(dict(fill_id=["F1"], start=[T("2024-06-17 02:10")], end=[T("2024-06-17 02:20")]))
    est = operator_draw(f["mag_l"], T("2024-06-17 03:00"), T("2024-06-17 03:17"), magnet_fills=mf)
    assert est.litres == pytest.approx(6.0, abs=0.5)
    assert "magnet_fill_in_fit_window" in est.method


def test_a_one_sided_estimate_needs_anchor_points_on_both_sides():
    """trend_pre_only and trend_post_only use the same anchor rule (`anchor_points`)."""
    import numpy as np
    idx = pd.date_range(pd.Timestamp("2024-06-17 00:00", tz="America/Chicago"), periods=300, freq="1min")
    level = pd.Series(np.linspace(70, 65, 300), idx)
    start, end = idx[120], idx[130]
    level.loc[end + pd.Timedelta(minutes=1):] = np.nan               # post side: 2 points only
    level.loc[idx[151]:idx[152]] = 60.0
    p = LheParams(max_reach_min=60)
    assert operator_draw(level, start, end, p=p).method == "no_post_level"
    assert operator_draw(level, start, end, p=LheParams(max_reach_min=60, anchor_points=2)).method == "trend_pre_only"
