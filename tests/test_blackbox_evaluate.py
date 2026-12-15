"""Black-box evaluation (#7): whole-episode and horizon rollouts, persistence, per-type metrics, trustworthy horizon."""

import numpy as np
import pandas as pd
import pytest

from fridge_twin.blackbox.evaluate import (cut_episode, horizon_errors, horizon_starts, lhe_per_fill,
                                           metrics_table, rollout_trace, trustworthy_horizon)
from fridge_twin.env import EnvConfig, Episode, ReplayBackend

from .blackbox_helpers import bb_episode


def test_horizon_starts_include_before_fill_and_skip_short_tails():
    s = horizon_starts(124, [50, 3], every=60, before_fill=10, min_len=6)
    assert (0, "grid") in s and (60, "grid") in s and (120, "grid") not in s
    assert (40, "before_fill:fill") in s and (0, "before_fill:fill") in s
    assert all(124 - st - 1 >= 6 for st, _ in s)


def test_cut_episode_is_a_fresh_episode_from_the_start_minute():
    ep = bb_episode(n=100, fill_at=50)
    c = cut_episode(ep, 40, 30)
    assert len(c) == 31 and c.frame.index[0] == ep.frame.index[40] and c.top_cup == ep.top_cup


def test_short_cut_at_the_end_still_runs():
    ep = bb_episode(n=100)
    tr = rollout_trace(cut_episode(ep, 90, 180), ReplayBackend(), EnvConfig())
    assert len(tr) == 10


def test_replay_backend_reproduces_the_record_and_never_loses_to_persistence():
    ep = bb_episode(n=150, fill_at=60)
    tr = rollout_trace(ep, ReplayBackend(), EnvConfig())
    assert len(tr) == 150
    assert np.allclose(tr["obs__nose_lhe_pct"], tr["rec__obs__nose_lhe_pct"])
    traces = [(ep.episode_id, k, s, rollout_trace(cut_episode(ep, s, 180), ReplayBackend(), EnvConfig()))
              for s, k in horizon_starts(len(ep), [60])]
    h = horizon_errors(traces)
    assert (h["twin_err"].abs() < 1e-9).all()
    assert trustworthy_horizon(h, "obs__nose_lhe_pct") is None


def test_persistence_error_is_zero_for_a_constant_channel():
    ep = bb_episode(n=100)
    traces = [(ep.episode_id, "grid", 0, rollout_trace(ep, ReplayBackend(), EnvConfig()))]
    h = horizon_errors(traces)
    sep = h[h["channel"] == "obs__separator_return_torr"]
    assert (sep["persistence_err"] == 0).all()


def test_metrics_omit_empty_types():
    ep = bb_episode(n=200)
    tr = rollout_trace(ep, ReplayBackend(), EnvConfig())
    traces = [(ep.episode_id, k, s, rollout_trace(cut_episode(ep, s, 180), ReplayBackend(), EnvConfig()))
              for s, k in horizon_starts(len(ep), [])]
    m = metrics_table({ep.episode_id: tr}, horizon_errors(traces), "replay")
    assert not (m["minute_type"] == "cold_fill").any()
    assert {"episode", "5", "30", "60", "180"} >= set(m["horizon"].astype(str))
    assert (m["n"] > 0).all()
    assert {"family", "episode", "channel", "horizon", "minute_type", "rmse", "mae", "persistence_rmse",
            "persistence_mae", "n"} <= set(m.columns)


def test_lhe_per_fill_compares_twin_and_operator_totals():
    ep = bb_episode(n=150, fill_at=60, draw_l=6.0)
    tr = rollout_trace(ep, ReplayBackend(), EnvConfig())
    t = lhe_per_fill({ep.episode_id: tr})
    assert len(t) == 1 and np.isclose(t["operator_l"].iat[0], 6.0) and np.isclose(t["twin_l"].iat[0], 6.0)


def test_fill_rows_at_a_horizon_come_from_rollouts_started_before_that_fill():
    ep = bb_episode(n=300, fill_at=100, fill_len=18)
    starts = horizon_starts(len(ep), [100], fill_types=["top_up"])
    assert (90, "before_fill:top_up") in starts
    traces = [(ep.episode_id, k, s, rollout_trace(cut_episode(ep, s, 180), ReplayBackend(), EnvConfig()))
              for s, k in starts]
    m = metrics_table({}, horizon_errors(traces), "replay")
    top = m[m["minute_type"] == "top_up"]
    assert set(top["horizon"]) == {"5", "30", "60", "180"} and (top["n"] == 1).all()


def test_trustworthy_horizon_needs_the_twin_worse_for_15_minutes_on_grid_starts():
    h = np.arange(1, 181)
    twin = np.where((h <= 2) | (h >= 50), 2.0, 0.5)          # worse at h = 1-2 (noise), then from 50 on
    rows = pd.DataFrame({"episode": "E1", "kind": "grid", "start": 0, "channel": "c", "h": h,
                         "twin_err": twin, "persistence_err": 1.0, "minute_type": "hold"})
    bf = rows.assign(kind="before_fill:top_up", twin_err=9.0)  # before-fill rollouts are not pooled
    assert trustworthy_horizon(pd.concat([rows, bf]), "c") == 49
    assert trustworthy_horizon(rows.assign(twin_err=0.5), "c") is None
