"""Observation selection on the real #2 train split, built from the current code (never outputs/)."""

import pandas as pd
import pytest

from fridge_twin.obs_select import data as D
from fridge_twin.obs_select.select import NAMED_CHECKS


@pytest.fixture(scope="module")
def out(tmp_path_factory, real_dataset):
    from fridge_twin.obs_select.__main__ import main
    ds, _ = real_dataset
    o = tmp_path_factory.mktemp("obs")
    assert main(["--dataset", str(ds), "--out", str(o)]) == 0
    return o


def test_must_keeps_kept(out):
    sel = pd.read_csv(out / "selection.csv").set_index("channel")
    assert sel.loc[list(D.MUST_KEEP), "kept"].all()


def test_every_check_present(out):
    chk = pd.read_csv(out / "redundancy_checks.csv")
    sel = pd.read_csv(out / "selection.csv").set_index("channel")
    neighbours = [f"{a.split('__', 1)[1]} vs {b.split('__', 1)[1]} (neighbouring resistors)"
                  for a, b in zip(D.RESISTORS_BY_HEIGHT, D.RESISTORS_BY_HEIGHT[1:])]
    assert list(chk.pair) == [n for n, _, _ in NAMED_CHECKS] + neighbours
    constant = set(sel.index[sel.reason == "constant on fit rows"])
    assert (chk.abs_r.notna() | chk.a.isin(constant) | chk.b.isin(constant)).all()


def test_derived_temperature_tracks_the_fridge_gauges(out):
    chk = pd.read_csv(out / "redundancy_checks.csv").set_index("pair")
    assert chk.loc["Fridge/1000 vs derived K", "abs_r"] > 0.9


def test_report_has_n95(out):
    assert "components for 95 % variance" in (out / "report.md").read_text()
