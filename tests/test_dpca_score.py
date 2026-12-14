import numpy as np
import pandas as pd

from DPCA.score import events, score_detector


def _idx(n, start="2025-01-01 10:00"):
    return pd.date_range(start, periods=n, freq="min", tz="UTC", name="t")


def _df(n=60):
    idx = _idx(n)
    return pd.DataFrame({"lbl__non_fill_kind": pd.Series(pd.NA, index=idx, dtype=object),
                         "lbl__boiloff_id": pd.Series(pd.NA, index=idx, dtype=object),
                         "lbl__fill_id": pd.Series(pd.NA, index=idx, dtype=object),
                         "lbl__nose_level_fault": pd.Series(pd.NA, index=idx, dtype=object),
                         "lbl__mode": "hold", "lbl__episode_id": pd.Series(pd.NA, index=idx, dtype=object),
                         "lbl__excluded_reason": pd.Series(pd.NA, index=idx, dtype=object)})


def test_events_from_labels():
    df = _df()
    df.iloc[2:7, df.columns.get_loc("lbl__non_fill_kind")] = "stall"
    df.iloc[10:15, df.columns.get_loc("lbl__boiloff_id")] = "B01"
    df.iloc[20:30, df.columns.get_loc("lbl__fill_id")] = "F9"
    df.iloc[40:50, df.columns.get_loc("lbl__fill_id")] = "F8"
    ev = events(df, {"F9"})
    assert list(ev.kind) == ["stall", "boiloff", "overfill"]
    assert list(ev.event_id) == ["stall_01", "B01", "F9"]
    assert ev.start.iloc[0] == df.index[2] and ev.end.iloc[0] == df.index[6]


def test_runs_split_on_gap_and_label_change():
    df = _df()
    df.iloc[0:3, df.columns.get_loc("lbl__nose_level_fault")] = True
    df.iloc[3:5, df.columns.get_loc("lbl__nose_level_fault")] = False
    df.iloc[5:8, df.columns.get_loc("lbl__nose_level_fault")] = True
    df = df.drop(df.index[6])  # gap inside the second run
    ev = events(df, set())
    assert list(ev.kind) == ["nose_level_fault"] * 3
    assert list(ev.event_id) == ["nose_level_fault_01", "nose_level_fault_02", "nose_level_fault_03"]


def _ev(rows):
    return pd.DataFrame(rows, columns=["event_id", "kind", "start", "end"])


def test_time_to_detect_and_not_scorable():
    idx = _idx(60)
    stat_idx = idx[:30]
    alarm = pd.Series(False, index=stat_idx)
    alarm.iloc[4] = True
    ev = _ev([("A", "stall", idx[0], idx[20]), ("B", "boiloff", idx[40], idx[50])])
    normal = pd.Series(True, index=idx)
    res, summ = score_detector(_df(60), alarm, stat_idx, ev, normal)
    a, b = res.iloc[0], res.iloc[1]
    assert a.scorable and a.detected is True and a.time_to_detect_min == 4
    assert not b.scorable and pd.isna(b.detected) and b.detected is not False
    assert pd.isna(b.time_to_detect_min)
    assert summ["per_kind"]["stall"] == {"n": 1, "scorable": 1, "detected": 1,
                                             "alarm_active_at_start": 0, "detected_in_grace": 0}
    assert summ["per_kind"]["boiloff"] == {"n": 1, "scorable": 0, "detected": 0,
                                               "alarm_active_at_start": 0, "detected_in_grace": 0}
    assert summ["per_kind"]["overfill"] == {"n": 0, "scorable": 0, "detected": 0,
                                                "alarm_active_at_start": 0, "detected_in_grace": 0}


def test_grace_window_detects_late_alarm():
    idx = _idx(60)
    alarm = pd.Series(False, index=idx)
    alarm.iloc[25] = True
    ev = _ev([("A", "stall", idx[10], idx[20])])
    res, _ = score_detector(_df(60), alarm, idx, ev, pd.Series(False, index=idx), grace_min=10)
    assert res.detected.iloc[0] is True and res.time_to_detect_min.iloc[0] == 15


def test_false_alarm_rate_counts_only_normal_scorable_minutes():
    idx = _idx(100)
    stat_idx = idx[10:]
    alarm = pd.Series(False, index=stat_idx)
    alarm.iloc[[0, 1, 50]] = True        # idx 10, 11, 60
    normal = pd.Series(True, index=idx)
    normal.iloc[50:70] = False           # idx 60 not normal
    normal.iloc[:11] = False             # idx 10 not normal
    df = pd.DataFrame({"lbl__mode": "production", "lbl__excluded_reason": pd.NA, "lbl__episode_id": pd.NA}, index=idx)
    _, s = score_detector(df, alarm, stat_idx, _ev([]), normal)
    n = int((normal.reindex(stat_idx)).sum())
    assert s["n_normal_scorable"] == n
    assert s["n_false_alarm"] == 1       # only idx 11
    assert s["false_alarm_rate"] == 1 / n
    assert s["sanity"]["production"] == 3 / 90
    assert s["sanity_counts"]["production"] == {"n_alarm": 3, "n_scorable": 90}
    assert s["sanity"]["pump_off"] is None and s["sanity"]["quench"] is None
    import json
    json.dumps(s)


def test_alarm_active_at_start_and_detected_in_grace_flags():
    idx = _idx(80)
    alarm = pd.Series(False, index=idx)
    alarm.iloc[14:32] = True  # A: first alarm 4 min after its end
    ev = _ev([("A", "stall", idx[5], idx[10]),      # alarm first on at 14 = end + 4: detected in grace
              ("B", "stall", idx[20], idx[25]),     # run began before the event: active at start
              ("C", "stall", idx[28], idx[35]),     # alarm starts inside the event (run on at 28, on at 27): active too
              ("D", "stall", idx[50], idx[55])])    # no alarm: missed
    alarm.iloc[28:32] = True
    df = _df(80)
    df.iloc[0:30, df.columns.get_loc("lbl__episode_id")] = "e1"
    df.iloc[20:26, df.columns.get_loc("lbl__mode")] = "production"
    res, summ = score_detector(df, alarm, idx, ev, pd.Series(False, index=idx), grace_min=10)
    assert list(res.detected_in_grace) == [True, False, False, False]
    assert list(res.alarm_active_at_start) == [False, True, True, False]
    assert list(res.time_to_detect_min.iloc[:3]) == [9, 0, 0] and pd.isna(res.time_to_detect_min.iloc[3])
    assert list(res["mode"].iloc[:2]) == ["hold", "production"]
    assert list(res.episode_frac) == [1.0, 1.0, 2 / 8, 0.0]
    assert summ["per_kind"]["stall"]["alarm_active_at_start"] == 2
    assert summ["per_kind"]["stall"]["detected_in_grace"] == 1


def test_alarm_starting_at_event_start_is_not_active_at_start():
    idx = _idx(40)
    alarm = pd.Series(False, index=idx)
    alarm.iloc[10:15] = True
    res, _ = score_detector(_df(40), alarm, idx, _ev([("A", "stall", idx[10], idx[20])]),
                            pd.Series(False, index=idx))
    assert res.detected.iloc[0] is True and res.time_to_detect_min.iloc[0] == 0
    assert not res.alarm_active_at_start.iloc[0] and not res.detected_in_grace.iloc[0]
