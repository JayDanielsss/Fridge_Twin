"""Black-box training (#7): window sampling with fill oversampling, inner early-stopping fold, a tiny real run."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from fridge_twin.blackbox.backend import BlackBoxBackend  # noqa: E402
from fridge_twin.blackbox.config import TwinConfig  # noqa: E402
from fridge_twin.blackbox.data import episode_arrays, simulate_valves  # noqa: E402
from fridge_twin.blackbox.train import inner_val_fold, sample_windows, train_family, train_fold  # noqa: E402
from fridge_twin.env import EnvConfig  # noqa: E402

from .blackbox_helpers import bb_dataset, bb_episode  # noqa: E402

TINY = TwinConfig.for_family("gru", hidden=8, rollout_min=30, windows_per_epoch=32, batch=8, max_epochs_stage1=4,
                             max_epochs_stage2=3, patience=10, lr_stage1=1e-2, lr_stage2=3e-3)


def _arrays(seeds=(0, 1, 2), fill=True):
    out = {}
    for s in seeds:
        ep = bb_episode(n=200, episode_id=f"E{900 + s}", seed=s, **({"fill_at": 80 + 10 * s} if fill else {}))
        out[ep.episode_id] = (episode_arrays(ep, None), episode_arrays(ep, simulate_valves(ep, EnvConfig())))
    return out


def test_window_sampler_hits_fills_at_least_at_the_requested_fraction():
    arrs = [a for a, _ in _arrays().values()]
    by_id = {a.episode_id: a for a in arrs}
    rng = np.random.default_rng(0)

    def share(w):
        return np.mean([np.isin(by_id[e].minute_type[s + 1:s + 31], ["top_up", "cold_fill"]).any() for e, s in w])

    natural = share(sample_windows(arrs, 30, 2000, 0.0, rng))
    assert 0.2 < natural < 0.4                       # uniform windows: 18 fill minutes in 200, 30-min windows
    assert share(sample_windows(arrs, 30, 2000, 0.9, rng)) >= 0.88
    w = sample_windows(arrs, 30, 1000, 0.25, rng)
    assert all(0 <= s and s + 30 < len(by_id[e]) for e, s in w)


def test_inner_validation_fold_is_not_the_outer_fold():
    assert all(inner_val_fold(k, 5) != k for k in range(5))


def test_tiny_training_run_lowers_validation_loss(tmp_path):
    arrs = _arrays(seeds=(0, 1, 2, 3))
    train = {e: v for e, v in arrs.items() if e != "E903"}
    val = {"E903": arrs["E903"][1]}
    model, scaler, medians, log, best = train_fold({e: a for e, (a, _) in train.items()},
                                                   {e: b for e, (_, b) in train.items()}, val, TINY)
    v = log.dropna(subset=["val_loss"])["val_loss"].to_numpy()
    assert v.min() < v[0]
    assert set(log["stage"]) == {1, 2} and len(best) == 2


def test_train_family_writes_folds_models_and_a_loadable_final(tmp_path):
    ds = bb_dataset(tmp_path / "ds", n_episodes=5, n=120)
    out = tmp_path / "out"
    train_family(ds, out, TINY.with_(max_epochs_stage1=1, max_epochs_stage2=1), folds=None, final=True)
    folds = pd.read_csv(out / "folds.csv")
    assert len(folds) == 5 and set(folds["fold"]) == set(range(5))
    for k in range(5):
        assert (out / "gru" / f"fold_{k}" / "model.pt").exists()
        assert (out / "gru" / f"fold_{k}" / "train_log.csv").exists()
    b = BlackBoxBackend(out / "gru" / "final" / "model.pt")
    assert b.meta["episodes"] == sorted(folds["episode"])
    assert b.reset(bb_episode(n=50))
