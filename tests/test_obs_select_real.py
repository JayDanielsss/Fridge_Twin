"""Observation selection on the real #2 train split. Skipped when the dataset has not been built."""

from pathlib import Path

import pandas as pd
import pytest

from fridge_twin.obs_select import data as D

DS = Path(__file__).resolve().parents[1] / "outputs" / "dataset"
pytestmark = pytest.mark.skipif(not (DS / "train.parquet").exists(), reason="run python -m fridge_twin.dataset first")


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    from fridge_twin.obs_select.__main__ import main
    o = tmp_path_factory.mktemp("obs")
    assert main(["--dataset", str(DS), "--out", str(o)]) == 0
    return o


def test_must_keeps_kept(out):
    sel = pd.read_csv(out / "selection.csv").set_index("channel")
    assert sel.loc[list(D.MUST_KEEP), "kept"].all()


def test_every_check_present(out):
    chk = pd.read_csv(out / "redundancy_checks.csv")
    sel = pd.read_csv(out / "selection.csv").set_index("channel")
    constant = set(sel.index[sel.reason == "constant on fit rows"])
    assert len(chk) == 13
    assert (chk.abs_r.notna() | chk.a.isin(constant) | chk.b.isin(constant)).all()


def test_report_has_n95(out):
    assert "components for 95 % variance" in (out / "report.md").read_text()
