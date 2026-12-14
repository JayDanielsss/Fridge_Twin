"""DPCA fit -> detect -> report on the real L06-L08 data, built from the current code (never outputs/).
Smaller --l-max and --k-max than the defaults keep it quick; the assertions do not depend on them."""

import json

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def out(tmp_path_factory, real_dataset):
    from DPCA.__main__ import main as dpca
    from fridge_twin.labels.__main__ import main as labels
    from fridge_twin.obs_select.__main__ import main as obs_select
    ds, _ = real_dataset
    lab, sel, o = (tmp_path_factory.mktemp(n) for n in ("labels", "obs", "dpca"))
    assert labels(["--out", str(lab)]) == 0
    assert obs_select(["--dataset", str(ds), "--out", str(sel)]) == 0
    common = ["--dataset", str(ds), "--out", str(o)]
    assert dpca(["fit", *common, "--labels", str(lab), "--selection", str(sel / "selection.csv"),
                 "--l-max", "4", "--k-max", "12"]) == 0
    assert dpca(["detect", *common, "--labels", str(lab)]) == 0
    assert dpca(["report", *common, "--labels", str(lab)]) == 0
    return o


def test_fit_detect_report_run(out):
    m = json.loads((out / "detector/manifest.json").read_text())
    assert 0 <= m["L"] <= 10 and len(m["cols"]) == 20
    assert len(json.loads((out / "twin_basis/manifest.json").read_text())["cols"]) == 17
    assert "Time to detect" in (out / "report.md").read_text()
    for f in ("detector/statistics_test.parquet", "detector/events.csv", "detector/detector_summary.json",
              "detector/t2_spe_L08.png", "detector/scree.png", "twin_basis/reconstruction.csv"):
        assert (out / f).exists(), f


def test_no_test_rows_in_fit(out):
    for fit in ("detector", "twin_basis"):
        meta = json.loads((out / fit / "manifest.json").read_text())["meta"]
        assert set(meta["fit_loads"]) <= {"L06", "L07"}


def test_statistics_cover_l08_only(out, real_dataset):
    st = pd.read_parquet(out / "detector/statistics_test.parquet")
    test = pd.read_parquet(real_dataset[0] / "test.parquet")
    assert {"t2", "spe", "alarm"} <= set(st.columns) and len(st) > 0
    assert st.index.isin(test.index).all()
