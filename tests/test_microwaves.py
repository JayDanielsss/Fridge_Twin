import numpy as np
import pandas as pd

from fridge_twin.labels.detect import detect
from fridge_twin.labels.episodes import cut_episodes
from fridge_twin.labels.microwaves import in_production, microwaves_on
from tests.synthetic import add_top_up, hold_frame


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


def _s(values, start="2024-06-28 18:00"):
    idx = pd.date_range(T(start), periods=len(values), freq="1min")
    return pd.Series(np.asarray(values, float), idx)


def _switch_on_then_off():
    """30 min cold, a 20 min rise 27 -> 95 C, 120 min on the hot plateau (+-2 C noise), then cooling."""
    rng = np.random.default_rng(0)
    cold = np.full(30, 27.0)
    rise = np.linspace(27.0, 95.0, 20)
    plateau = 95.0 + rng.uniform(-2.0, 2.0, 120)
    tail = 27.0 + 68.0 * np.exp(-np.arange(60) / 8.0)
    return _s(np.r_[cold, rise, plateau, tail]), (30, 50, 170)


def test_rise_switches_on_and_plateau_noise_keeps_it_on():
    s, (a, b, c) = _switch_on_then_off()
    on = microwaves_on(s)
    assert not on.iloc[:a].any()
    assert on.iloc[a + 5:b].all()
    assert on.iloc[b:c].all()


def test_cooling_tail_is_off():
    """After the microwaves go off the splitter stays hot for ~20-30 min while it cools: that is not 'on'."""
    s, (a, b, c) = _switch_on_then_off()
    on = microwaves_on(s)
    assert not on.iloc[c + 3:].any()


def test_hot_plateau_after_a_gap_is_on_and_the_gap_is_off():
    on = microwaves_on(_s(np.r_[np.full(30, 95.0), np.full(10, np.nan), np.full(30, 95.0)]))
    assert on.iloc[:30].all()
    assert not on.iloc[30:40].any()
    assert on.iloc[40:].all()


def test_missing_splitter_means_off():
    assert not microwaves_on(_s(np.full(20, np.nan))).any()


def test_production_is_boosters_or_microwaves_on():
    idx = pd.date_range(T("2024-06-28 18:00"), periods=4, freq="1min")
    pump = pd.Series(["backing", "boosters", "backing", "off"], idx)
    mw = pd.Series([False, False, True, False], idx)
    assert in_production(pump, mw).tolist() == [False, True, True, False]
    assert in_production(pump, None).tolist() == [False, True, False, False]


def test_detect_treats_microwaves_on_as_production():
    """With microwaves on (pumps still backing), a 0.5-turn opening is the production feed, not a fill."""
    f = hold_frame()
    f["microwaves"] = False
    f.loc[T("2024-06-17 01:00"):T("2024-06-17 03:00"), "microwaves"] = True
    f.loc[T("2024-06-17 01:30"):T("2024-06-17 02:30"), "rv"] = 0.5
    res = detect(f)
    assert res.fills.empty
    assert (res.minute_mode.loc[T("2024-06-17 01:30"):T("2024-06-17 02:30")] == "production_feed").all()


def test_detect_marks_a_fill_with_microwaves_on_as_a_production_fill():
    f = add_top_up(hold_frame(), "2024-06-17 01:23", minutes=18, nose_from=31.0)
    f["microwaves"] = False
    f.loc[T("2024-06-17 01:00"):T("2024-06-17 02:00"), "microwaves"] = True
    res = detect(f)
    assert len(res.fills) == 1 and res.fills.iloc[0]["mode"] == "production"


def test_microwaves_on_cuts_episodes_like_boosters():
    idx = pd.date_range(T("2024-06-17 00:00"), T("2024-06-18 23:59"), freq="1min")
    f = pd.DataFrame(index=idx, data=dict(pump="backing", p_fridge=600.0, nose=80.0, rv=0.0, microwaves=False))
    f.loc[T("2024-06-17 12:00"):T("2024-06-17 15:59"), "microwaves"] = True
    loads = pd.DataFrame(dict(load_id=["L08"], start=[idx[0]], end=[idx[-1]]))
    fills = pd.DataFrame(dict(fill_id=["F1", "F2"], start=[T("2024-06-17 03:00"), T("2024-06-18 03:00")],
                              end=[T("2024-06-17 03:20"), T("2024-06-18 03:20")], mode="hold"))
    quenches = pd.DataFrame(columns=["time_central", "kind", "source"])
    ep, ex = cut_episodes(f, loads, fills, pd.DataFrame(columns=["start", "end"]), quenches)
    prod = ex[ex.reason == "production"]
    assert len(prod) == 1
    assert prod.iloc[0].start == T("2024-06-17 12:00") and prod.iloc[0].end == T("2024-06-17 15:59")
    assert "microwaves" in prod.iloc[0].detail
    assert ep.iloc[0].end == T("2024-06-17 11:59")
