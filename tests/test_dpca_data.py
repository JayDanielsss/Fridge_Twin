import pandas as pd

from DPCA.data import abnormal_mask, channels, fit_mask, overfill_fill_ids, segment_id
from fridge_twin.obs_select.data import log_channels


def test_log_channels_rule_unchanged():  # obs_select keeps its output
    raw = pd.DataFrame({"a_torr": [1, 50.0], "b_torr": [5, 20.0], "c_ohm": [-1, 100.0], "d_slm": [1, 100.0]})
    assert log_channels(raw) == ["a_torr"]


def test_channels(tmp_path):
    p = tmp_path / "selection.csv"
    pd.DataFrame({
        "channel": ["obs__x", "act__rv_pos_turns", "obs__z", "obs__y"],
        "kept": [True, True, False, True],
    }).to_csv(p, index=False)
    assert channels(p, "detector") == ["obs__x", "act__rv_pos_turns", "obs__y"]
    assert channels(p, "twin_basis") == ["obs__x", "obs__y"]


def _df(**cols):
    n = len(next(iter(cols.values())))
    base = {"lbl__episode_id": [None] * n, "lbl__boiloff_id": [None] * n, "lbl__non_fill_kind": [None] * n,
            "lbl__fill_id": [None] * n, "lbl__nose_level_fault": [False] * n, "lbl__mode": ["hold"] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_segment_id_splits_non_episode_runs():
    df = _df(lbl__mode=["hold", "hold", "production", "production", "pump_off", "production"],
             lbl__episode_id=["E1", "E1", None, None, None, None])
    assert list(segment_id(df)) == ["E1", "E1", "production:1", "production:1", "pump_off:2", "production:3"]


def test_detector_mask_drops_abnormal_twin_keeps_it():
    df = _df(
        lbl__episode_id=["E1", "E2", "E3", "E4", "E5", None],
        lbl__non_fill_kind=[None, "stall", None, None, None, None],
        lbl__boiloff_id=[None, None, "B1", None, None, None],
        lbl__fill_id=[None, None, None, "F9", None, None],
        lbl__nose_level_fault=[False, False, False, False, True, False],
        lbl__mode=["hold", "hold", "boiloff", "hold", "hold", "production"],
    )
    assert list(fit_mask(df, "detector", {"F9"})) == [True, False, False, False, False, False]
    assert list(fit_mask(df, "twin_basis", {"F9"})) == [True, True, True, True, True, False]
    assert list(abnormal_mask(df, {"F9"})) == [False, True, True, True, True, False]


def test_overfill_fill_ids(tmp_path):
    pd.DataFrame({"fill_id": ["F1", "F2"], "overfill": [False, True]}).to_csv(tmp_path / "fills.csv", index=False)
    assert overfill_fill_ids(tmp_path) == {"F2"}
