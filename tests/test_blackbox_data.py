"""Black-box twin data (#7): the L08 guard, channels, transforms, minute types, NaN filling and folds."""

import numpy as np
import pandas as pd
import pytest

from fridge_twin.blackbox import data
from fridge_twin.blackbox.data import (EXO_FEATURES, PREDICTED, REPLAYED, EpisodeArrays, Scaler, assign_folds,
                                       episode_arrays, fill_exo_nans, load_train)
from fridge_twin.env.episodes import OBS_CHANNELS, VALVE_CHANNELS

from .blackbox_helpers import bb_dataset, bb_episode, bb_frame


def test_loader_refuses_l08_rows(tmp_path):
    d = pd.concat([bb_frame(episode_id="E901"), bb_frame(episode_id="E902", load="L08", start="2024-07-01")])
    d.to_parquet(tmp_path / "train.parquet")
    with pytest.raises(ValueError, match="L08"):
        load_train(tmp_path)


def test_loader_refuses_non_train_rows(tmp_path):
    f = bb_frame()
    f["lbl__split"] = "test"
    f.to_parquet(tmp_path / "train.parquet")
    with pytest.raises(ValueError, match="split"):
        load_train(tmp_path)


def test_loader_never_opens_test_parquet(tmp_path, monkeypatch):
    bb_dataset(tmp_path)
    bb_frame(load="L08").to_parquet(tmp_path / "test.parquet")
    read, real = [], pd.read_parquet
    monkeypatch.setattr(data.pd, "read_parquet", lambda p, *a, **k: (read.append(str(p)), real(p, *a, **k))[1])
    eps = load_train(tmp_path)
    assert len(eps) == 5 and all(p.endswith("train.parquet") for p in read)


def test_predicted_channels_are_the_14_not_valve_or_replayed():
    assert len(PREDICTED) == 14 and len(EXO_FEATURES) == 18
    assert not set(PREDICTED) & (set(REPLAYED) | set(VALVE_CHANNELS.values()))
    assert set(PREDICTED) | set(REPLAYED) | set(VALVE_CHANNELS.values()) == set(OBS_CHANNELS)


def test_scaler_round_trips_including_log_channels():
    f = pd.DataFrame({"obs__fridge_1000_torr": [1.0, 10.0, 600.0], "obs__nose_lhe_pct": [0.0, 50.0, 100.0]})
    s = Scaler.fit([f], list(f))
    for c in f:
        assert np.allclose(s.from_z(c, s.to_z(c, f[c].to_numpy())), f[c].to_numpy())
    assert np.isclose(s.mean["obs__fridge_1000_torr"], np.mean(np.log10([1.0, 10.0, 600.0])))
    assert np.isnan(s.to_z("obs__fridge_1000_torr", np.array([0.0])))[0]
    assert Scaler.from_dict(s.to_dict()) == s


def test_minute_types_and_draw_mask():
    a = episode_arrays(bb_episode(n=240, fill_at=150, boiloff_at=20), None)
    assert {"hold", "top_up", "boiloff"} <= set(a.minute_type)
    assert a.fill_start == [150]
    assert np.isclose(a.draw.sum(), 6.0) and a.draw_mask.all()
    f = bb_frame(n=240, fill_at=150)
    f["lbl__fill_lhe_drawn_l"] = np.nan
    from fridge_twin.env import Episode
    b = episode_arrays(Episode("E901", f), None)
    assert not b.draw_mask[150:168].any() and b.draw_mask[:150].all()
    assert b.obs.shape == (240, 14) and b.exo.shape == (240, 18) and b.sat_high.shape == (240, 14)


def test_exo_nan_filled_forward_then_median():
    x = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan]])
    out = fill_exo_nans(x, np.array([9.0, 8.0]))
    assert np.array_equal(out, [[9.0, 1.0], [2.0, 1.0], [2.0, 1.0]])


def _fake(eid, cold=0, boil=False, n=1000):
    t = np.array(["hold"] * n, dtype=object)
    if boil:
        t[:50] = "boiloff"
    return EpisodeArrays(eid, np.zeros((n, 14)), np.zeros((n, 18)), np.zeros((n, 14), bool), np.zeros((n, 14), bool),
                         np.zeros(n), np.ones(n, bool), t, [100 * i for i in range(cold)],
                         ["cold_fill"] * cold)


def test_folds_split_the_two_boiloff_episodes_and_spread_cold_fills():
    eps = {f"E{i:03d}": _fake(f"E{i:03d}", cold=(2 if i in (1, 4, 7) else 1 if i in (10, 13, 16) else 0),
                              boil=i in (11, 12)) for i in range(1, 20)}
    folds = assign_folds(eps, 5)
    assert set(folds.values()) == set(range(5)) and len(folds) == 19
    assert folds["E011"] != folds["E012"]
    for k in range(5):
        assert sum(len(eps[e].fill_start) for e, f in folds.items() if f == k) >= 1
    assert assign_folds(eps, 5) == folds
    sizes = [sum(1 for f in folds.values() if f == k) for k in range(5)]
    assert max(sizes) - min(sizes) <= 1


def test_valve_track_follows_commands_at_drive_speed():
    from fridge_twin.blackbox.data import simulate_valves
    from fridge_twin.env import EnvConfig
    ep = bb_episode(n=60, fill_at=5, fill_len=20)
    track = simulate_valves(ep, EnvConfig())
    assert track.mean.shape == (60, 3) and track.end.shape == (60, 3)
    assert track.end[0, 0] == 0.0
    assert track.end[4, 0] == 0.0 and np.isclose(track.end[5, 0], 3.0) and 0.0 < track.mean[5, 0] < 3.0
    assert np.isclose(track.end[24, 0], 3.0)
    assert np.allclose(track.end[:, 2], track.end[0, 2], atol=0.01)   # GV bypass held at its recorded position
