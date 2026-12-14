from types import SimpleNamespace

import numpy as np
import pandas as pd

from fridge_twin.dataset.minute_labels import HEAT_EX_TOP_FAULT_OHM, heat_ex_top_fault, minute_labels, nose_fault, nose_stale


def T(s):
    return pd.Timestamp(s, tz="America/Chicago")


IDX = pd.date_range(T("2024-06-17 00:00"), T("2024-06-17 23:59"), freq="1min")


def _lab(**kw):
    empty = dict(fills=pd.DataFrame(columns=["fill_id", "type", "start", "end", "operator_lhe_drawn_L", "episode_id"]),
                 non_fills=pd.DataFrame(columns=["non_fill_id", "kind", "start", "end"]),
                 boiloff=pd.DataFrame(columns=["boiloff_id", "start", "end"]),
                 episodes=pd.DataFrame(columns=["episode_id", "episode_type", "start", "end"]),
                 exclusions=pd.DataFrame(columns=["start", "end", "reason"]))
    empty.update(kw)
    return SimpleNamespace(**empty)


PUMP = pd.Series("backing", IDX)


def test_fill_minutes_are_inclusive():
    fills = pd.DataFrame(dict(fill_id=["F001"], type=["top_up"], start=[T("2024-06-17 10:00")],
                              end=[T("2024-06-17 10:17")], operator_lhe_drawn_L=[4.2], episode_id=["E001"]))
    out = minute_labels(IDX, _lab(fills=fills), PUMP)
    hit = out[out.lbl__fill_id == "F001"]
    assert len(hit) == 18
    assert (hit.lbl__fill_type == "top_up").all() and (hit.lbl__fill_lhe_drawn_l == 4.2).all()
    assert out.lbl__fill_id.isna().sum() == len(IDX) - 18


def test_episode_and_non_fill_and_boiloff_ids():
    lab = _lab(episodes=pd.DataFrame(dict(episode_id=["E001"], episode_type=["hold"], start=[T("2024-06-17 00:00")], end=[T("2024-06-17 12:00")])),
               non_fills=pd.DataFrame(dict(non_fill_id=["N001"], kind=["blip"], start=[T("2024-06-17 03:00")],
                                           end=[T("2024-06-17 03:01")])),
               boiloff=pd.DataFrame(dict(boiloff_id=["B01"], start=[T("2024-06-17 14:00")], end=[T("2024-06-17 15:00")])))
    out = minute_labels(IDX, lab, PUMP)
    assert out.lbl__episode_id.eq("E001").sum() == 721
    assert out.lbl__non_fill_kind.eq("blip").sum() == 2
    assert out.lbl__boiloff_id.eq("B01").sum() == 61
    assert (out.loc[T("2024-06-17 14:30"), "lbl__mode"]) == "boiloff"


def test_mode_priority():
    pump = PUMP.copy()
    pump[T("2024-06-17 05:00"):T("2024-06-17 06:00")] = "boosters"
    pump[T("2024-06-17 20:00"):T("2024-06-17 20:10")] = "no data"
    pump[T("2024-06-17 22:00"):T("2024-06-17 22:10")] = "off"
    lab = _lab(boiloff=pd.DataFrame(dict(boiloff_id=["B01"], start=[T("2024-06-17 14:00")], end=[T("2024-06-17 15:00")])),
               exclusions=pd.DataFrame(dict(start=[T("2024-06-17 14:30")], end=[T("2024-06-17 14:40")],
                                            reason=["atm_window"])))
    out = minute_labels(IDX, lab, pump)
    m = out.lbl__mode
    # a quench, atm or data-gap exclusion makes the minute `excluded`, above every other mode
    assert m[T("2024-06-17 14:35")] == "excluded" and out.lbl__excluded_reason[T("2024-06-17 14:35")] == "atm_window"
    assert m[T("2024-06-17 22:05")] == "pump_off"
    assert m[T("2024-06-17 14:10")] == "boiloff"
    assert m[T("2024-06-17 05:30")] == "production"
    assert m[T("2024-06-17 20:05")] == "no_data"
    assert m[T("2024-06-17 01:00")] == "hold"


def test_nose_stale():
    nose = pd.Series(np.linspace(100, 0, len(IDX)), IDX)
    nose.iloc[100:130] = 55.0      # 30 min flat, mid-range -> stale
    nose.iloc[300:309] = 40.0      # 9 min -> not stale
    nose.iloc[400:410] = 30.0      # 10 min -> stale (HOLD updates ~every 30 min; CONT changes every few)
    nose.iloc[500:600] = 100.0     # flat at full (saturated) -> not stale
    st = nose_stale(nose)
    assert st.iloc[100:130].all() and st.iloc[400:410].all() and st.sum() == 40


def test_hold_staircase_is_stale():
    """Jul 7 2024: HOLD samples at 04:42, 05:12, 05:42 and flat in between."""
    nose = pd.Series(np.repeat([60.0, 55.0, 50.0, 45.0], 30), IDX[:120])
    assert nose_stale(nose).all()


def test_nose_fault_is_full_reading_with_dry_ann_plate():
    """Jul 6 2024: the probe read 100% for hours while Ann-Plate Top read ~1030 ohm (warm, dry)."""
    idx = IDX[:4]
    nose = pd.Series([100.0, 100.0, 99.5, 60.0], idx)
    ap = pd.Series([1030.0, 1460.0, 1050.0, 1030.0], idx)
    assert list(nose_fault(nose, ap)) == [True, False, True, False]
    assert not nose_fault(nose, pd.Series(np.nan, idx)).any()


def test_float_noise_from_minute_averages_does_not_break_a_run():
    nose = pd.Series(91.126, IDX[:30]) + np.where(np.arange(30) % 2, 5e-14, 0.0)
    assert nose_stale(nose).all()


def test_touching_episodes_do_not_share_a_minute():
    eps = pd.DataFrame(dict(episode_id=["E001", "E002"], episode_type=["hold", "hold"], start=[T("2024-06-17 00:00"), T("2024-06-17 10:18")],
                            end=[T("2024-06-17 10:17"), T("2024-06-17 23:59")]))
    fills = pd.DataFrame(dict(fill_id=["F001"], type=["top_up"], start=[T("2024-06-17 10:00")],
                              end=[T("2024-06-17 10:17")], operator_lhe_drawn_L=[4.2], episode_id=["E001"]))
    out = minute_labels(IDX, _lab(episodes=eps, fills=fills), PUMP)
    assert out.loc[T("2024-06-17 10:17"), "lbl__episode_id"] == "E001"   # the fill's last minute
    assert out.loc[T("2024-06-17 10:18"), "lbl__episode_id"] == "E002"
    assert out.lbl__episode_id.notna().sum() == len(IDX)


def test_overlapping_intervals_of_one_kind_are_an_error():
    eps = pd.DataFrame(dict(episode_id=["E001", "E002"], episode_type=["hold", "hold"], start=[T("2024-06-17 00:00"), T("2024-06-17 10:17")],
                            end=[T("2024-06-17 10:17"), T("2024-06-17 23:59")]))
    import pytest
    with pytest.raises(ValueError, match="E001.*E002|overlap"):
        minute_labels(IDX, _lab(episodes=eps), PUMP)


def test_exclusions_that_make_a_minute_excluded():
    rs = ["quench", "atm_window", "data_gap", "no_fill", "fragment", "partial_fill", "production"]
    hours = range(1, 2 * len(rs), 2)
    ex = pd.DataFrame(dict(start=[T(f"2024-06-17 {h:02d}:00") for h in hours],
                           end=[T(f"2024-06-17 {h:02d}:30") for h in hours], reason=rs))
    out = minute_labels(IDX, _lab(exclusions=ex), PUMP)
    got = {r: out.lbl__mode[T(f"2024-06-17 {h:02d}:10")] for r, h in zip(rs, hours)}
    # no_fill / fragment / partial_fill are hold-mode time that is not cut into an episode
    assert got == dict(quench="excluded", atm_window="excluded", data_gap="excluded", no_fill="hold",
                       fragment="hold", partial_fill="hold", production="hold")
    assert set(out.lbl__mode) <= {"hold", "production", "boiloff", "pump_off", "excluded", "no_data"}


def test_a_quench_beats_the_pump_state_and_boiloff():
    pump = PUMP.copy()
    pump[T("2024-06-17 05:00"):T("2024-06-17 06:00")] = "boosters"
    lab = _lab(boiloff=pd.DataFrame(dict(boiloff_id=["B01"], start=[T("2024-06-17 14:00")], end=[T("2024-06-17 15:00")])),
               exclusions=pd.DataFrame(dict(start=[T("2024-06-17 05:30"), T("2024-06-17 14:30")],
                                            end=[T("2024-06-17 05:40"), T("2024-06-17 14:40")],
                                            reason=["quench", "quench"])))
    m = minute_labels(IDX, lab, pump).lbl__mode
    assert m[T("2024-06-17 05:35")] == "excluded" and m[T("2024-06-17 05:45")] == "production"
    assert m[T("2024-06-17 14:35")] == "excluded" and m[T("2024-06-17 14:45")] == "boiloff"


def test_mode_minutes_per_split():
    from fridge_twin.dataset.card import mode_minutes
    d = pd.DataFrame(dict(lbl__split=["train"] * 3 + ["test"], lbl__mode=["hold", "hold", "excluded", "boiloff"]))
    t = mode_minutes(d)
    assert t.loc["hold", "train"] == 2 and t.loc["excluded", "train"] == 1 and t.loc["boiloff", "test"] == 1
    assert t.loc["pump_off"].sum() == 0


def test_card_prints_the_label_params():
    from fridge_twin.dataset.card import _label_params
    from fridge_twin.labels.detect import Params
    from fridge_twin.labels.episodes import EpisodeParams
    text = "\n".join(_label_params(dict(detect=Params(), episodes=EpisodeParams(max_episode_h=20.0))))
    assert "`Params` (detect)" in text and "'nose_fault_ap_ohm': 1080.0" in text
    assert "`EpisodeParams` (episodes)" in text and "'max_episode_h': 20.0" in text
    assert _label_params(None) == []


def test_label_counts_per_split_and_test_only():
    from fridge_twin.dataset.card import label_counts
    d = pd.DataFrame(dict(lbl__split=["train"] * 4 + ["test"] * 4,
                          lbl__mode="hold",
                          lbl__fill_id=["F1", "F1", None, "F2", None, "F3", "F3", None],
                          lbl__fill_type=["top_up", "top_up", None, "cold_fill", None, "top_up", "top_up", None],
                          lbl__nose_level_fault=[False] * 4 + [True, False, True, True]))
    t = label_counts(d).set_index("label")
    assert t.loc["lbl__fill_id", "train_events"] == 2 and t.loc["lbl__fill_id", "test_minutes"] == 2
    assert t.loc["lbl__fill_type = cold_fill", "train_minutes"] == 1
    assert t.loc["lbl__nose_level_fault", "test_events"] == 2 and t.loc["lbl__nose_level_fault", "test_only"]
    assert not t.loc["lbl__fill_id", "test_only"]


def test_test_only_labels_carry_a_reason():
    from fridge_twin.dataset.card import label_counts
    d = pd.DataFrame(dict(lbl__split=["train", "test", "test"], lbl__mode="hold",
                          lbl__nose_level_fault=[False, True, False], lbl__new_flag=[False, True, False]))
    t = label_counts(d).set_index("label")
    assert "ADR-0005" in t.loc["lbl__nose_level_fault", "why_test_only"]
    assert t.loc["lbl__new_flag", "why_test_only"] == "no reason recorded"


def test_microwaves_on_is_production_even_with_the_pumps_in_hold():
    """Jun 28 2024: microwaves on at 19:04 (ECL #5935), boosters only at ~20:04. Microwaves on is production."""
    mw = pd.Series(False, IDX)
    mw[T("2024-06-17 19:04"):T("2024-06-17 20:03")] = True
    out = minute_labels(IDX, _lab(), PUMP, microwaves=mw)
    assert (out.loc[T("2024-06-17 19:04"):T("2024-06-17 20:03"), "lbl__mode"] == "production").all()
    assert out.loc[T("2024-06-17 19:03"), "lbl__mode"] == "hold"
    assert out.loc[T("2024-06-17 20:04"), "lbl__mode"] == "hold"


def test_boiloff_beats_microwaves_on():
    mw = pd.Series(True, IDX)
    lab = _lab(boiloff=pd.DataFrame(dict(boiloff_id=["B01"], start=[T("2024-06-17 14:00")], end=[T("2024-06-17 15:00")])))
    out = minute_labels(IDX, lab, PUMP, microwaves=mw)
    assert out.loc[T("2024-06-17 14:30"), "lbl__mode"] == "boiloff"
    assert out.loc[T("2024-06-17 16:00"), "lbl__mode"] == "production"


def test_heat_ex_top_above_the_coldest_resistor_reading_is_a_fault():
    """Heat-Ex Bottom/Ann-Plate Top never read above ~1459/1506 ohm (about 1 K); Heat-Ex Top reached 1707 at ~23 Torr."""
    hx = pd.Series([1080.0, 1320.0, 1505.0, HEAT_EX_TOP_FAULT_OHM, 1707.0, np.nan])
    assert heat_ex_top_fault(hx).tolist() == [False, False, False, False, True, False]
