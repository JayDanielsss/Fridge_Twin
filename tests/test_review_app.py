"""The review window (labels.review) and the window CLI (labels.window), headless on small synthetic events.

The plot panels and logbook caption need the real labels, so they are stubbed out; everything the reviewer does
(clicks, keys, verdicts, relabels, saves, messages) runs for real against a review.csv in tmp_path."""

import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fridge_twin import sources as S  # noqa: E402
from fridge_twin.labels import plots, review, window  # noqa: E402
from fridge_twin.labels.plots import _write_review, get_review, read_review, set_review  # noqa: E402
from fridge_twin.labels.review import ReviewApp, _parse_time, build_queue, review_keymaps  # noqa: E402

ROWS = [  # id, category, kind, start, end, flagged
    ("F001", "cold_fill", "cold_fill (hold)", "2024-06-06 20:11", "2024-06-06 20:29", False),
    ("F002", "top_up", "top_up (hold)", "2024-06-07 03:00", "2024-06-07 03:20", True),
    ("B01", "boiloff", "boiloff", "2024-06-08 01:00", "2024-06-08 05:00", False),
    ("M001", "mention", "logbook_unmatched", "2024-06-09 10:00", "2024-06-09 10:00", True),
]


def _ev(rows=ROWS) -> pd.DataFrame:
    return pd.DataFrame([dict(id=i, category=c, kind=k, start=S.central(a), end=S.central(b), load="L06",
                              logbook_ids="", summary=f"{k} summary", needs_confirmation=f)
                         for i, c, k, a, b, f in rows])


AMBIGUOUS = pd.DataFrame([
    dict(case_id="F002", kind="fill_long_fill", subject="F002 L06", detail="long fill",
         question="What happened with the fill at 03:00?"),
    dict(case_id="M001", kind="logbook_unmatched", subject="ECL #1", detail="no fill in the DAQ",
         question="Was the logged time off?"),
])
ANSWERS = {"F002::What happened with the fill at 03:00?": dict(answer="A normal top-up after a transfer.",
                                                               asked_at="2026-12-01 10:00")}
LAB = SimpleNamespace(ambiguous=AMBIGUOUS)


@pytest.fixture(autouse=True)
def _no_panels(monkeypatch):
    """Stub the parts that need the real labels: the data panels and the logbook caption."""
    def draw_axes(axes, lab, t0, t1, focus=None, **kw):
        axes[0].set_ylim(-0.4, 3.5)
        axes[0].set_xlim(t0, t1)

    def plot_window(lab, t0, t1, title, path, focus=None, caption=None):
        fig, axes = plt.subplots(6, 1, sharex=True)
        draw_axes(axes, lab, t0, t1)
        return fig

    monkeypatch.setattr(plots, "draw_axes", draw_axes)
    monkeypatch.setattr(plots, "plot_window", plot_window)
    monkeypatch.setattr(plots, "_caption", lambda *a, **k: ["Logbook lines: none in this window"])
    yield
    plt.close("all")


def _app(tmp_path, queue=("F001", "F002", "B01", "M001"), **kw) -> ReviewApp:
    _write_review(tmp_path, _ev())
    return ReviewApp(LAB, _ev(), tmp_path, list(queue), **kw)


def _row(tmp_path, eid):
    e = _ev().set_index("id").loc[eid]
    return get_review(tmp_path, eid, f"{e.start:%Y-%m-%d %H:%M}")


# ----------------------------------------------------------------------------- build_queue

def test_build_queue_filters(tmp_path):
    ev = _ev()
    _write_review(tmp_path, ev)
    r = read_review(tmp_path, live=True)
    assert build_queue(ev, r) == ["F001", "F002", "B01", "M001"]
    assert build_queue(ev, r, ids=["f002", "B01"]) == ["F002", "B01"]
    with pytest.raises(SystemExit, match="F999"):
        build_queue(ev, r, ids=["F001", "F999"])
    assert build_queue(ev, r, category="fill") == ["F001", "F002"]
    assert build_queue(ev, r, category="mention") == ["M001"]
    assert build_queue(ev, r, flagged=True) == ["F002", "M001"]


def test_todo_ignores_an_orphan_row_that_reuses_the_id(tmp_path):
    old = _ev([("F002", "top_up", "top_up (hold)", "2024-06-05 03:00", "2024-06-05 03:20", False)])
    _write_review(tmp_path, old)
    set_review(tmp_path, "F002", "2024-06-05 03:00", verdict="ok")
    _write_review(tmp_path, _ev())                            # that F002 is gone; a new F002 took the id
    raw = read_review(tmp_path)
    assert ((raw.id == "F002") & (raw.verdict == "ok")).sum() == 1   # the orphan, still holding its verdict
    assert "F002" in build_queue(_ev(), raw, todo=True)       # the live F002 has no verdict yet
    set_review(tmp_path, "F001", "2024-06-06 20:11", verdict="wrong")
    assert build_queue(_ev(), read_review(tmp_path), todo=True) == ["F002", "B01", "M001"]


# ----------------------------------------------------------------------------- times

def test_set_time_saves_before_changing_memory(tmp_path):
    app = _app(tmp_path)
    e = app.event
    assert app.set_time("start", e.start - pd.Timedelta(minutes=5, seconds=20))
    assert _row(tmp_path, "F001").new_start == "2024-06-06 20:06" and app.new_start == S.central("2024-06-06 20:06")
    # a start after the end is refused, with a message in the window, and nothing changes
    assert not app.set_time("start", e.end + pd.Timedelta(minutes=10))
    assert "not be before the end" in app.message.get_text()
    assert app.new_start == S.central("2024-06-06 20:06") and _row(tmp_path, "F001").new_start == "2024-06-06 20:06"
    # an end before the (new) start too
    assert not app.set_time("end", e.start - pd.Timedelta(minutes=30))
    assert app.new_end is None and _row(tmp_path, "F001").new_end == ""
    # a save that fails (review.csv gone) leaves memory as it was and says so in the window
    (tmp_path / "review.csv").unlink()
    assert not app.set_time("start", e.start - pd.Timedelta(minutes=1))
    assert app.new_start == S.central("2024-06-06 20:06") and "not saved" in app.message.get_text()


def test_setting_the_label_time_again_clears_it(tmp_path):
    app = _app(tmp_path)
    app.set_time("end", app.event.end + pd.Timedelta(minutes=4))
    app.set_time("end", app.event.end)
    assert app.new_end is None and _row(tmp_path, "F001").new_end == ""


def test_retiming_a_mention_moves_its_end_along(tmp_path):
    app = _app(tmp_path)
    app.goto("M001")
    e = app.event
    assert e.start == e.end
    assert app.set_time("start", e.start + pd.Timedelta(minutes=30))        # past the mention's own minute
    r = _row(tmp_path, "M001")
    assert (r.new_start, r.new_end) == ("2024-06-09 10:30", "2024-06-09 10:31")
    assert app.set_time("end", S.central("2024-06-09 10:50"))               # give it a real duration (20 min)
    assert app.set_time("start", S.central("2024-06-09 11:00"))             # past it again: keeps the 20 min
    r = _row(tmp_path, "M001")
    assert (r.new_start, r.new_end) == ("2024-06-09 11:00", "2024-06-09 11:20")
    assert app.set_time("end", S.central("2024-06-09 09:00"))               # before the start: start moves back
    r = _row(tmp_path, "M001")
    assert (r.new_start, r.new_end) == ("2024-06-09 08:40", "2024-06-09 09:00")
    assert app.message.get_text() == ""


def test_nudge_and_reset(tmp_path):
    app = _app(tmp_path)
    app._on_key(SimpleNamespace(key="["))
    app._on_key(SimpleNamespace(key="["))
    app._on_key(SimpleNamespace(key="}"))
    r = _row(tmp_path, "F001")
    assert (r.new_start, r.new_end) == ("2024-06-06 20:09", "2024-06-06 20:30")
    assert "new 06-06 20:09 - 06-06 20:30" in app.status.get_text()
    app._on_key(SimpleNamespace(key="r"))
    r = _row(tmp_path, "F001")
    assert (r.new_start, r.new_end) == ("", "") and app.new_start is None and app.new_end is None


# ----------------------------------------------------------------------------- verdicts, kinds, goto

def test_verdict_at_the_end_of_the_queue(tmp_path):
    app = _app(tmp_path, queue=["F001", "B01"])
    app._on_key(SimpleNamespace(key="1"))
    assert app.eid == "B01"
    app._on_key(SimpleNamespace(key="4"))                       # the last one: saved, stays, says so
    assert app.eid == "B01" and _row(tmp_path, "B01").verdict == "exclude"
    assert "last event" in app.message.get_text() and "EXCLUDED\nwill be dropped" == app.verdict_txt.get_text()
    app._on_key(SimpleNamespace(key="0"))
    assert _row(tmp_path, "B01").verdict == "" and app.verdict_txt.get_text() == "no verdict"
    assert _row(tmp_path, "F001").verdict == "ok"


def test_set_kind_round_trip(tmp_path):
    app = _app(tmp_path)
    assert app.kind_radio.value_selected == "cold_fill (hold)"
    app._kind_clicked("top_up (hold)")
    assert _row(tmp_path, "F001").new_kind == "top_up (hold)" and "relabelled" in app.status.get_text()
    app.step(1)
    app.step(-1)
    assert app.kind_radio.value_selected == "top_up (hold)" and app.new_kind == "top_up (hold)"
    app.set_kind("cold_fill (hold)")                            # its own kind again: relabel cleared
    assert _row(tmp_path, "F001").new_kind == "" and app.new_kind == ""
    assert "relabelled" not in app.status.get_text()


def test_invalid_kind_puts_the_radio_dot_back(tmp_path):
    app = _app(tmp_path)
    app.set_kind("boiloff")
    # logbook_unmatched is in the list (M001's own kind) but is not a relabel target: the save is refused
    app.kind_radio.set_active(app.kinds.index("logbook_unmatched"))   # as a click would
    assert app.kind_radio.value_selected == "boiloff" and app.new_kind == "boiloff"
    assert _row(tmp_path, "F001").new_kind == "boiloff" and "not saved" in app.message.get_text()
    assert not app.set_kind("nonsense")
    assert app.kind_radio.value_selected == "boiloff" and "unknown kind" in app.message.get_text()


def test_goto_miss_is_shown_in_the_window(tmp_path):
    app = _app(tmp_path)
    assert not app.goto("F999")
    assert "F999 is not in this review queue" in app.message.get_text() and app.eid == "F001"
    assert app.goto("b01") and app.eid == "B01" and app.message.get_text() == ""


def test_flagged_event_shows_the_rag_question_and_answer(tmp_path):
    app = _app(tmp_path, rag_answers=ANSWERS)
    assert "Q:" not in app.logtxt.get_text()                    # F001 is not flagged
    app.goto("F002")
    text = app.logtxt.get_text()
    assert "What happened with the fill at 03:00?" in text and "A normal top-up" in text
    app.goto("M001")
    assert "Was the logged time off?" in app.logtxt.get_text() and "not asked yet" in app.logtxt.get_text()


# ----------------------------------------------------------------------------- bad stored values

def test_garbled_stored_time_does_not_crash(tmp_path):
    _write_review(tmp_path, _ev())
    r = read_review(tmp_path)
    r.loc[r.id == "F001", "new_start"] = "20:5O yesterday"
    r.loc[r.id == "F002", "new_end"] = "2024-03-10 02:30"       # does not exist in Central time (DST gap)
    r.to_csv(tmp_path / "review.csv", index=False)
    app = ReviewApp(LAB, _ev(), tmp_path, ["F001", "F002"])
    assert app.new_start is None and "new_start in review.csv" in app.message.get_text()
    app.step(1)
    assert app.new_end is None and "DST gap" in app.message.get_text()
    app.reset_times()                                           # the fix: saved, message gone
    assert _row(tmp_path, "F002").new_end == "" and app.message.get_text() == ""


def test_parse_time():
    assert _parse_time("") is None
    t = _parse_time("2024-11-03 01:30")                         # ambiguous: the first occurrence (CDT)
    assert t.utcoffset() == pd.Timedelta(hours=-5)
    for bad in ("2024-03-10 02:30", "garbage", "2024-06-06", "2024-06-06 20:05:00"):
        with pytest.raises(ValueError):
            _parse_time(bad)


# ----------------------------------------------------------------------------- keymaps

def test_review_keymaps_are_restored():
    before = {k: list(v) for k, v in matplotlib.rcParams.items() if k.startswith("keymap.")}
    with review_keymaps():
        assert matplotlib.rcParams["keymap.quit"] == [] and matplotlib.rcParams["keymap.yscale"] == []
        assert matplotlib.rcParams["keymap.xscale"] == []
        assert "left" not in matplotlib.rcParams["keymap.back"]
        assert "s" in " ".join(matplotlib.rcParams["keymap.save"])  # other default keys stay
    assert {k: list(v) for k, v in matplotlib.rcParams.items() if k.startswith("keymap.")} == before


def test_review_main_uses_and_restores_the_keymaps(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(review, "build", lambda *a, **k: LAB)
    monkeypatch.setattr(S, "data_root", lambda *a, **k: tmp_path)
    monkeypatch.setattr(plots, "events", lambda lab: _ev())
    monkeypatch.setattr(window, "_interactive_backend", lambda: "Agg")
    monkeypatch.setattr(plt, "show", lambda *a, **k: seen.update(quit=list(matplotlib.rcParams["keymap.quit"])))
    quit_before = list(matplotlib.rcParams["keymap.quit"])
    assert "q" in quit_before
    assert review.main(["--todo", "--out", str(tmp_path)]) == 0
    assert seen["quit"] == [] and matplotlib.rcParams["keymap.quit"] == quit_before


# ----------------------------------------------------------------------------- window CLI

@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setattr(window, "build", lambda *a, **k: LAB)
    monkeypatch.setattr(S, "data_root", lambda *a, **k: tmp_path)
    monkeypatch.setattr(plots, "events", lambda lab: _ev())
    (tmp_path / "plots").mkdir()
    _write_review(tmp_path / "plots", _ev())

    def run(*args):
        return window.main([*args, "--out", str(tmp_path)])
    return run


def test_window_verdict_flags(cli, tmp_path):
    pdir = tmp_path / "plots"
    cli("F001", "--verdict", "exclude", "--save")
    assert _row(pdir, "F001").verdict == "exclude"
    cli("F001", "--clear-verdict", "--save")
    assert _row(pdir, "F001").verdict == ""
    with pytest.raises(SystemExit):
        cli("F001", "--verdict", "ok")                          # needs --save
    with pytest.raises(SystemExit):
        cli("F001", "--verdict", "maybe", "--save")
    with pytest.raises(SystemExit):
        cli("F001", "--verdict", "ok", "--clear-verdict", "--save")


def test_window_reset_times_and_clear_kind(cli, tmp_path):
    pdir = tmp_path / "plots"
    cli("F001", "--start", "-5m", "--end", "+2m", "--kind", "top_up (hold)", "--save")
    r = _row(pdir, "F001")
    assert (r.new_start, r.new_end, r.new_kind) == ("2024-06-06 20:06", "2024-06-06 20:31", "top_up (hold)")
    cli("F001", "--reset-times", "--save")
    r = _row(pdir, "F001")
    assert (r.new_start, r.new_end, r.new_kind) == ("", "", "top_up (hold)")
    cli("F001", "--clear-kind", "--save")
    assert _row(pdir, "F001").new_kind == ""
    with pytest.raises(SystemExit):
        cli("F001", "--reset-times", "--start", "-5m", "--save")


def test_window_start_alone_after_the_end_is_a_clean_exit(cli, tmp_path):
    with pytest.raises(SystemExit, match="not saved: .*before end"):
        cli("F001", "--start", "20:45", "--save")               # the label ends 20:29
    assert _row(tmp_path / "plots", "F001").new_start == ""


def test_window_prints_why_an_event_is_flagged(cli, tmp_path, capsys):
    (tmp_path / "rag_answers.json").write_text(json.dumps(ANSWERS))
    cli("F002")
    out = capsys.readouterr().out
    assert "needs confirmation" in out and "What happened with the fill at 03:00?" in out
    assert "A normal top-up after a transfer." in out
    cli("F001")
    assert "needs confirmation" not in capsys.readouterr().out


def test_definitions_pop_up_with_id_letters_and_every_kind(tmp_path):
    app = _app(tmp_path)
    fig = app.show_definitions()
    text = "\n".join(t.get_text() for t in fig.texts)
    assert "N = " in text and "F = " in text and "B = " in text and "M = " in text and "E = " in text
    assert "vapour_cooling" in text and "production_feed" in text and "N001 is the first non-fill" in text
    assert app.show_definitions() is fig                   # brought back, not opened twice
    plt.close(fig)
    app._on_key(SimpleNamespace(key="d"))                  # d opens it again once closed
    assert app._defs_fig is not fig and plt.fignum_exists(app._defs_fig.number)


def test_title_says_what_the_id_means(tmp_path):
    app = _app(tmp_path)
    assert "F001 = fill #1" in app.title.get_text()
    app.goto("M001")
    assert "M001 = logbook mention #1" in app.title.get_text()
    assert plots.id_meaning("N012") == "non-fill #12" and plots.id_meaning("B04") == "boil-off #4"
    assert plots.id_meaning("X1") == "X1"
