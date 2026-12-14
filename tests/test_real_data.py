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


def test_review_app_saves_times_verdicts_and_notes(lab, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from types import SimpleNamespace

    import matplotlib.dates as mdates

    from fridge_twin.labels.plots import _write_review, events, read_review
    from fridge_twin.labels.review import ReviewApp, build_queue

    ev = events(lab)
    _write_review(tmp_path, ev)
    queue = build_queue(ev, read_review(tmp_path), category="fill")
    assert queue[0] == "F001" and all(q.startswith("F") for q in queue)
    app = ReviewApp(lab, ev, tmp_path, queue)
    e = app.event
    # left click sets the start, right click the end, at the cursor time rounded to the minute
    t = e.start - pd.Timedelta(minutes=6, seconds=20)
    app._on_click(SimpleNamespace(inaxes=app.axes[2], xdata=mdates.date2num(t), button=1))
    app._on_key(SimpleNamespace(key="}"))                       # end one minute later than the label's
    row = read_review(tmp_path).set_index("id").loc["F001"]
    assert row.new_start == f"{e.start - pd.Timedelta(minutes=6):%Y-%m-%d %H:%M}"
    assert row.new_end == f"{e.end + pd.Timedelta(minutes=1):%Y-%m-%d %H:%M}"
    app.set_time("end", e.start - pd.Timedelta(hours=1))        # end before start: ignored
    assert read_review(tmp_path).set_index("id").loc["F001"].new_end == row.new_end
    app.note_box.set_val("RV opens at the new start")            # TextBox submits on set_val
    app._on_key(SimpleNamespace(key="1"))                       # ok, saved, next event
    assert app.eid == queue[1]
    app.verdict("wrong")
    r = read_review(tmp_path).set_index("id")
    assert (r.loc["F001", "verdict"], r.loc["F001", "note"]) == ("ok", "RV opens at the new start")
    assert r.loc[queue[1], "verdict"] == "wrong" and r.loc[queue[1], "new_start"] == ""
    app.goto("f001")
    assert app.new_start is not None and app.note_box.text == "RV opens at the new start"
    app.reset_times()
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F001", "new_start"] == r.loc["F001", "new_end"] == "" and r.loc["F001", "verdict"] == "ok"
    _write_review(tmp_path, ev)                                 # regenerating keeps all of it
    assert read_review(tmp_path).set_index("id").loc[queue[1], "verdict"] == "wrong"


def test_review_app_exclude_and_escape(lab, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from fridge_twin.labels.plots import _write_review, events, read_review
    from fridge_twin.labels.review import ReviewApp

    ev = events(lab)
    _write_review(tmp_path, ev)
    app = ReviewApp(lab, ev, tmp_path, ["F001", "F002", "F003"])
    app._on_key(SimpleNamespace(key="4"))                       # exclude, saved, next
    app._on_key(SimpleNamespace(key="x"))                       # x is exclude too
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F001", "verdict"] == r.loc["F002", "verdict"] == "exclude" and app.eid == "F003"
    app.goto("F001")
    assert "EXCLUDED" in app.verdict_txt.get_text()
    # Esc while typing leaves the box (saving the note) and keeps the window open
    app.note_box.begin_typing()
    app.note_box.set_val("duplicate of F003")
    app._on_key(SimpleNamespace(key="escape"))
    assert not app.note_box.capturekeystrokes and plt.fignum_exists(app.fig.number)
    assert read_review(tmp_path).set_index("id").loc[app.eid, "note"] == "duplicate of F003"
    app._on_key(SimpleNamespace(key="escape"))                  # Esc otherwise closes the window
    assert not plt.fignum_exists(app.fig.number)


def test_review_app_relabels_the_kind(lab, tmp_path):
    import matplotlib
    matplotlib.use("Agg")

    from fridge_twin.labels.plots import _write_review, display_kinds, events, read_review
    from fridge_twin.labels.review import ReviewApp

    ev = events(lab)
    kinds = display_kinds(ev)
    assert {"top_up (hold)", "cold_fill (production)", "boiloff", "stall", "logbook_unmatched"} <= set(kinds)
    assert set(ev.kind) <= set(kinds)                          # every event's own kind can be picked
    _write_review(tmp_path, ev)
    app = ReviewApp(lab, ev, tmp_path, ["F002", "F001"])
    assert app.kind_radio.value_selected == "top_up (hold)"
    app._kind_clicked("cold_fill (hold)")                       # the radio list calls this
    assert read_review(tmp_path).set_index("id").loc["F002", "new_kind"] == "cold_fill (hold)"
    app.verdict("ok")                                           # verdict keeps the relabel, moves on
    assert app.eid == "F001" and app.kind_radio.value_selected == "cold_fill (hold)" and app.new_kind == ""
    app.step(-1)
    assert app.kind_radio.value_selected == "cold_fill (hold)" and "relabelled" in app.status.get_text()
    app.set_kind("top_up (hold)")                               # its own kind again: relabel cleared
    r = read_review(tmp_path).set_index("id")
    assert r.loc["F002", "new_kind"] == "" and r.loc["F002", "verdict"] == "ok"
    app.set_kind("stall")
    _write_review(tmp_path, ev)                                 # regenerating keeps it
    assert read_review(tmp_path).set_index("id").loc["F002", "new_kind"] == "stall"


def test_window_save_kind(lab, tmp_path, monkeypatch):
    from fridge_twin.labels import window
    from fridge_twin.labels.plots import _write_review, events, read_review
    monkeypatch.setattr(window, "build", lambda *a, **k: lab)
    (tmp_path / "plots").mkdir()
    _write_review(tmp_path / "plots", events(lab))
    window.main(["F002", "--kind", "cold_fill (hold)", "--save", "--out", str(tmp_path)])
    assert read_review(tmp_path / "plots").set_index("id").loc["F002", "new_kind"] == "cold_fill (hold)"
    with pytest.raises(SystemExit):
        window.main(["F002", "--kind", "nonsense", "--save", "--out", str(tmp_path)])


@pytest.mark.parametrize("size", [(15, 10), (14.4, 8.3), (12, 7.2)])
def test_review_window_text_never_overlaps(lab, tmp_path, size):
    """No two texts in the review window overlap, and no text runs into a panel, box or button it is not part of,
    on a big, a laptop-sized and a small window, for a plain fill, a flagged fill with a proposed start, an
    unmatched mention, the vapour-cooling non-fill, and with a long red message."""
    import matplotlib
    matplotlib.use("Agg")
    from fridge_twin.labels.plots import _write_review, events, set_review
    from fridge_twin.labels.review import ReviewApp, overlapping_texts

    ev = events(lab)
    _write_review(tmp_path, ev)
    f003 = ev.set_index("id").loc["F003"]
    set_review(tmp_path, "F003", f"{f003.start:%Y-%m-%d %H:%M}",
               new_start=f"{f003.start - pd.Timedelta(minutes=1):%Y-%m-%d %H:%M}")
    mention = ev[ev.kind == "logbook_unmatched"].id.iloc[0]
    queue = ["F001", "F003", mention, "N001"]
    app = ReviewApp(lab, ev, tmp_path, queue)
    app.fig.set_size_inches(*size)
    app._layout()
    for k in range(len(queue)):
        app.show(k)
        assert overlapping_texts(app.fig) == [], (size, queue[k])
    app.say("not saved: " + "a very long reason " * 30)
    assert overlapping_texts(app.fig) == [], (size, "long message")
    assert app.message.get_text().count("\n") <= 1  # wrapped to at most two lines
