"""The black-box twin's data on the real dataset (outputs/dataset, read-only): L06 + L07 only, folds."""

from pathlib import Path

import numpy as np
import pytest

from fridge_twin.blackbox.data import assign_folds, episode_arrays, load_train

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "outputs" / "dataset"

pytestmark = pytest.mark.skipif(not (DATASET / "train.parquet").exists(), reason="outputs/dataset not built")


@pytest.fixture(scope="module")
def arrays():
    eps = load_train(DATASET)
    return eps, {e: episode_arrays(ep, None) for e, ep in eps.items()}


def test_real_loader_reads_only_l06_l07(arrays):
    eps, _ = arrays
    assert {ep.load for ep in eps.values()} == {"L06", "L07"}
    assert len(eps) == 19


def test_real_folds_split_e011_e012_and_spread_cold_fills(arrays):
    _, arr = arrays
    folds = assign_folds(arr, 5)
    assert folds["E011"] != folds["E012"]
    cold = [sum(t == "cold_fill" for e, a in arr.items() if folds[e] == k for t in a.fill_types) for k in range(5)]
    assert sum(cold) == 9 and min(cold) >= 1


def test_real_arrays_have_the_minute_types_and_draws(arrays):
    _, arr = arrays
    types = np.concatenate([a.minute_type for a in arr.values()])
    assert {"hold", "top_up", "cold_fill", "boiloff"} <= set(types)
    assert sum(len(a.fill_start) for a in arr.values()) == 48


def test_real_folds_are_balanced_in_episodes_and_minutes(arrays):
    _, arr = arrays
    folds = assign_folds(arr, 5)
    n = [sum(1 for f in folds.values() if f == k) for k in range(5)]
    mins = [sum(len(arr[e]) for e, f in folds.items() if f == k) for k in range(5)]
    assert max(n) <= 5 and min(n) >= 3
    assert max(mins) <= 2.0 * min(mins)
