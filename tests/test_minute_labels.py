from types import SimpleNamespace

import numpy as np
import pandas as pd

from fridge_twin.dataset.minute_labels import minute_labels, nose_stale


def T(s):
    return pd.Timestamp(s, tz="America/Chicago")


IDX = pd.date_range(T("2024-06-17 00:00"), T("2024-06-17 23:59"), freq="1min")


def _lab(**kw):
    empty = dict(fills=pd.DataFrame(columns=["fill_id", "type", "start", "end", "operator_lhe_drawn_L", "episode_id"]),
                 non_fills=pd.DataFrame(columns=["non_fill_id", "kind", "start", "end"]),
                 boiloff=pd.DataFrame(columns=["boiloff_id", "start", "end"]),
                 episodes=pd.DataFrame(columns=["episode_id", "start", "end"]),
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
    lab = _lab(episodes=pd.DataFrame(dict(episode_id=["E001"], start=[T("2024-06-17 00:00")], end=[T("2024-06-17 12:00")])),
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
    # an exclusion (outside an episode) is not a fridge mode: it stays in lbl__excluded_reason
    assert m[T("2024-06-17 14:35")] == "boiloff" and out.lbl__excluded_reason[T("2024-06-17 14:35")] == "atm_window"
    assert m[T("2024-06-17 22:05")] == "pump_off"
    assert m[T("2024-06-17 14:10")] == "boiloff"
    assert m[T("2024-06-17 05:30")] == "production"
    assert m[T("2024-06-17 20:05")] == "no_data"
    assert m[T("2024-06-17 01:00")] == "hold"


def test_nose_stale():
    nose = pd.Series(np.linspace(100, 0, len(IDX)), IDX)
    nose.iloc[100:130] = 55.0      # 30 min flat, mid-range -> stale
    nose.iloc[300:329] = 40.0      # 29 min -> not stale
    nose.iloc[500:600] = 100.0     # flat at full -> not stale
    st = nose_stale(nose)
    assert st.iloc[100:130].all() and st.sum() == 30
