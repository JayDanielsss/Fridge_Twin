import numpy as np
import pandas as pd

from fridge_twin import util as U


def test_runs_and_equal_runs():
    idx = pd.date_range("2024-06-17", periods=8, freq="1min", tz=U.CENTRAL)
    m = pd.Series([0, 1, 1, 0, 1, 0, 0, 1], idx).astype(bool)
    assert U.runs(m) == [(idx[1], idx[2]), (idx[4], idx[4]), (idx[7], idx[7])]
    assert U.runs(pd.Series(False, idx)) == []
    assert U.equal_runs(np.array(["a", "a", "b", "a"], dtype=object)) == [(0, 2, "a"), (2, 3, "b"), (3, 4, "a")]
    assert U.equal_runs([]) == []
    assert U.true_runs([True, True, False, True]) == [(0, 2), (3, 4)]


def test_run_lengths():
    change = np.array([True, False, False, True, False, True])
    assert list(U.run_lengths(change)) == [3, 3, 3, 2, 2, 1]


def test_in_intervals_is_closed_with_margin():
    idx = pd.date_range("2024-06-17", periods=10, freq="1min", tz=U.CENTRAL)
    hit = U.in_intervals(idx, [idx[2]], [idx[4]])
    assert list(np.flatnonzero(hit)) == [2, 3, 4]
    hit = U.in_intervals(idx, [idx[2]], [idx[4]], margin=U.MIN)
    assert list(np.flatnonzero(hit)) == [1, 2, 3, 4, 5]


def test_md_table():
    df = pd.DataFrame(dict(a=[1, np.nan], t=pd.to_datetime(["2024-06-17 01:02", "2024-06-17 03:04"]).tz_localize(U.CENTRAL),
                           s=["x|y", "two\nlines"]))
    out = U.md_table(df)
    assert out.splitlines()[0] == "| a | t | s |"
    assert "| 1.0 | 2024-06-17 01:02 | x\\|y |" in out and "|  | 2024-06-17 03:04 | two lines |" in out
    assert U.md_table(df.iloc[:0]) == "_none_\n"
    assert U.md_table(pd.DataFrame({"n": [3]}, index=pd.Index(["L06"], name="load"))).startswith("| load | n |")


def test_short_name():
    assert U.short_name("obs__fridge_100_torr") == "fridge_100_torr"
    assert U.short_name("PC1") == "PC1"
