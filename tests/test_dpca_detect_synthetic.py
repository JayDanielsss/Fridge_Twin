"""End to end on synthetic data: fit -> leave-one-load-out limits -> statistics -> alarms -> scoring."""

import numpy as np
import pandas as pd

from DPCA.core import fit_model, prepare, spe, t2
from DPCA.limits import alarms, lolo_limits
from DPCA.score import score_detector

COLS = ["x1", "x2", "x3"]


def _frame(n, seed, load, start):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="min", tz="UTC", name="t")
    a = np.cumsum(rng.normal(size=n)) * 0.1
    df = pd.DataFrame({"x1": a + rng.normal(scale=0.1, size=n), "x2": 2 * a + rng.normal(scale=0.1, size=n),
                       "x3": rng.normal(size=n)}, index=idx)
    df["ctx__load"] = load
    return df


def test_injected_fault_is_detected_with_expected_delay_and_clean_part_is_quiet():
    train = pd.concat([_frame(400, 0, "L06", "2025-01-01"), _frame(400, 1, "L07", "2025-01-03")])
    seg = pd.Series("S", index=train.index)
    mask = pd.Series(True, index=train.index)
    L, k = 1, 3  # 3 of 6 lagged columns; the broken x1-x2 relation is left to SPE
    model = fit_model(train, COLS, L, k, seg, mask)
    lim = lolo_limits(train, COLS, L, k, seg, mask)

    test = _frame(120, 2, "L08", "2025-02-01")
    f0, f1 = 60, 75                                 # 15 minutes of broken x1-x2 correlation
    test.iloc[f0:f1, test.columns.get_loc("x2")] += 3.0
    X = prepare(model, test, pd.Series("T", index=test.index))
    ts, ss = t2(model, X), spe(model, X)
    alarm = alarms(ts, ss, lim)

    assert not alarm[alarm.index < test.index[f0]].any()      # clean part: no alarm
    ev = pd.DataFrame([("fault", "stall", test.index[f0], test.index[f1 - 1])],
                      columns=["event_id", "kind", "start", "end"])
    df = test.assign(lbl__mode="hold", lbl__episode_id="e", lbl__excluded_reason=pd.NA)
    res, summ = score_detector(df, alarm, X.index, ev, pd.Series(True, index=test.index))
    r = res.iloc[0]
    assert r.scorable and r.detected is True
    assert r.time_to_detect_min == 2                          # alarm on the 3rd over-limit minute
    assert not r.alarm_active_at_start and not r.detected_in_grace
    assert summ["per_kind"]["stall"]["detected"] == 1
