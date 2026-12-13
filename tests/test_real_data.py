"""The issue's named examples, on the real L06-L08 data. Skipped when Data_Analaysis is not there."""

import pandas as pd
import pytest

from fridge_twin import sources as S

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None

pytestmark = pytest.mark.skipif(ROOT is None, reason="Data_Analaysis store not available")


def T(s):
    return pd.Timestamp(s).tz_localize("America/Chicago")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from fridge_twin.labels.pipeline import build
    return build(ROOT, cache_dir=tmp_path_factory.mktemp("cache"))


def test_jun17_fill_is_a_top_up(lab):
    f = lab.fills
    hit = f[(f.start >= T("2024-06-17 01:15")) & (f.start <= T("2024-06-17 01:35"))]
    assert len(hit) == 1
    fill = hit.iloc[0]
    assert fill.type == "top_up" and fill["mode"] == "hold"
    assert fill.max_run_turns == pytest.approx(3.0, abs=0.05)
    assert fill.nose_start_pct == pytest.approx(31, abs=3)
    assert fill.nose_end_pct == 100.0
    assert 0 < fill.operator_lhe_drawn_L < 15


@pytest.mark.parametrize("start,end", [("2024-06-14", "2024-06-16"), ("2024-07-07", "2024-07-08 12:00")])
def test_boiloff_periods_are_boiloff_not_fills(lab, start, end):
    bo = lab.boiloff[(lab.boiloff.start >= T(start)) & (lab.boiloff.start < T(end))]
    assert len(bo) >= 1
    for b in bo.itertuples():
        inside = lab.fills[(lab.fills.start <= b.end) & (lab.fills.end >= b.start)]
        assert inside.empty


def test_jul7_dry_spell_and_next_fill(lab):
    b = lab.boiloff[lab.boiloff.start.dt.date == pd.Timestamp("2024-07-07").date()].iloc[0]
    assert abs(b.nose_dry_start - T("2024-07-07 11:13")) <= pd.Timedelta(minutes=15)
    assert abs(b.nose_dry_end - T("2024-07-08 02:22")) <= pd.Timedelta(minutes=15)
    next_fill = lab.fills[lab.fills.start == b.next_fill_at].iloc[0]
    assert next_fill.type == "cold_fill"


def test_ecl_5867_is_listed(lab):
    m = lab.mentions[lab.mentions.entry == "ECL #5867"]
    assert len(m) >= 1
    unmatched = m[m.match_kind == "none"]
    assert len(unmatched) == len(m)
    assert set(lab.ambiguous.case_id) >= set(unmatched.mention_id)


def test_every_non_fill_has_a_reason(lab):
    assert lab.non_fills.reason.str.len().gt(0).all()


def test_review_plots_are_written_and_review_csv_keeps_verdicts(lab, tmp_path):
    from fridge_twin.labels.plots import _write_review, events, write_plots
    pdir = write_plots(lab, tmp_path, only=["F047", "B04"])
    assert (pdir / "events" / "F047.png").exists() and (pdir / "events" / "B04.png").exists()
    assert not (pdir / "review.csv").exists()          # partial runs leave review.csv alone
    ev = events(lab)
    _write_review(pdir, ev[ev.id.isin(["F047", "B04", "N011"])])
    review = pd.read_csv(pdir / "review.csv", dtype=str, keep_default_na=False)
    review.loc[review.id == "F047", ["verdict", "note"]] = ["ok", "matches ECL #5620"]
    review.to_csv(pdir / "review.csv", index=False)
    _write_review(pdir, ev[ev.id.isin(["F047", "N011"])])   # B04 had no verdict, so it just goes
    again = pd.read_csv(pdir / "review.csv", dtype=str, keep_default_na=False).set_index("id")
    assert again.loc["F047", "verdict"] == "ok" and again.loc["F047", "note"] == "matches ECL #5620"
    assert "B04" not in again.index
    _write_review(pdir, ev[ev.id.isin(["N011"])])            # F047 had a verdict, so it is kept
    kept = pd.read_csv(pdir / "review.csv", dtype=str, keep_default_na=False).set_index("id")
    assert kept.loc["F047", "verdict"] == "ok" and "no longer labelled" in kept.loc["F047", "kind"]
    # ids are renumbered when labels change: the verdict follows the event's start time
    renumbered = ev[ev.id.isin(["F047", "N011"])].assign(id=lambda d: d.id.map({"F047": "F046", "N011": "N010"}))
    _write_review(pdir, renumbered)
    moved = pd.read_csv(pdir / "review.csv", dtype=str, keep_default_na=False).set_index("id")
    assert moved.loc["F046", "verdict"] == "ok" and "F047" not in moved.index


def test_every_report_check_passes(lab):
    from fridge_twin.labels.report import _checks
    chk = _checks(lab)
    assert len(chk) == 4 and (chk.result == "pass").all(), chk.to_string()
