"""Interactive label review: step through the labelled events, correct their times, confirm or reject them.

    python -m fridge_twin.labels.review                  # every event, starting at the first without a verdict
    python -m fridge_twin.labels.review --todo           # only events without a verdict yet
    python -m fridge_twin.labels.review --flagged        # only events flagged "needs confirmation"
    python -m fridge_twin.labels.review --category fill  # fill | boiloff | non_fill | mention
    python -m fridge_twin.labels.review F001 F002 B04    # just these events
    python -m fridge_twin.labels.review --go F047        # everything, opening at F047

Everything is saved to `<out>/plots/review.csv` as you go (the same file the review plots write, and
regenerating the plots keeps it): `verdict` (ok / wrong / unsure / exclude), `note`, `new_start` / `new_end`
when you move the label's edges, and `new_kind` when you relabel the event. Everything here can also be done from the
command line with `python -m fridge_twin.labels.window ID ... --save` (--start/--end, --kind/--clear-kind, --note,
--verdict/--clear-verdict, --reset-times).

Mouse (with the toolbar's zoom/pan off)
  left click            set the label's new start at the cursor
  right click           set the label's new end at the cursor
Keys
  1 / 2 / 3             verdict ok / wrong / unsure, save, go to the next event
  4 or x                verdict exclude (drop this event from the labels), save, go to the next event
  n or ->   b or <-     next / previous event
  [ ]   { }             move the new start / new end 1 minute earlier / later
  r                     reset the times to the label's own (clears new_start / new_end)
  0                     clear the verdict
  Esc                   close the window (everything is already saved); while typing in a box, leave the box
The "relabel as" list on the right changes the event's kind (e.g. a top-up that was a cold fill, a stall that was a
fill, or an unmatched logbook mention that marks a missed fill: set its times, then pick its kind); picking the
event's own kind again undoes it. The note box saves when you press Enter or click away from it; the "go to" box jumps to an event id.
Zoom and pan with the toolbar; "home" (h) returns to the event's view. The toolbar reads out the cursor time.
matplotlib's quit (q) and log-scale (l, k) keys are off in this window.
For an unmatched logbook mention (start == end), a start set past its end moves the end along (keeping the proposed
duration, at least 1 min). For other events a click that would put the start at or after the end is refused.
Anything that could not be saved, and bad values read back from review.csv, are shown in red under the status line.
For an event flagged "needs confirmation", the question put to the ELOG RAG and its cached answer are shown first
under the plot.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import textwrap
from pathlib import Path

import pandas as pd

from .. import sources as S
from .pipeline import DEFAULT_LOADS, build
from .window import PROPOSED, REPO, draw_proposed, flag_lines, flag_reasons, load_rag_answers

FMT = "%Y-%m-%d %H:%M"
ERROR = "#d03b3b"
VERDICT_COLOR = {"ok": "#008a17", "wrong": "#d03b3b", "unsure": "#c77c00", "exclude": "#6a4ce2", "": "#666666"}
CATEGORIES = {"fill": ("top_up", "cold_fill"), "boiloff": ("boiloff",), "non_fill": ("non_fill",),
              "mention": ("mention",)}
OUR_KEYS = {"1", "2", "3", "4", "x", "0", "n", "b", "left", "right", "[", "]", "{", "}", "r", "escape"}
VERDICT_KEYS = {"1": "ok", "2": "wrong", "3": "unsure", "4": "exclude", "x": "exclude"}
# matplotlib's default keys that would close the window (q) or wreck the panels (log scale) are switched off too
DROPPED_KEYMAPS = ("keymap.quit", "keymap.quit_all", "keymap.xscale", "keymap.yscale")
ONE_MIN = pd.Timedelta(minutes=1)
CAPTION_LINES = 8  # lines of text under the plot (flag reasons first, then the logbook lines)


def _parse_time(s: str) -> pd.Timestamp | None:
    """A stored 'YYYY-MM-DD HH:MM' Central time, or None if blank. ValueError for anything else. An ambiguous time
    (the repeated hour when DST ends) is read as its first occurrence (CDT); a time that does not exist (the hour
    skipped when DST starts) is a ValueError."""
    import datetime as dt
    if not s:
        return None
    try:
        if len(s) != 16:
            raise ValueError
        t = pd.Timestamp(dt.datetime.strptime(s, FMT))
    except (ValueError, TypeError):
        raise ValueError(f"{s!r} is not a time ('YYYY-MM-DD HH:MM')") from None
    try:
        return t.tz_localize(S.CENTRAL, ambiguous=True, nonexistent="raise")
    except Exception:  # pytz's NonExistentTimeError is not a ValueError
        raise ValueError(f"{s!r} does not exist in US Central time (DST gap)") from None


def _fmt_time(t: pd.Timestamp | None) -> str:
    return "" if t is None else f"{t:{FMT}}"


def _is_mention(e: pd.Series) -> bool:
    return e.start == e.end or str(e.kind).startswith("logbook_unmatched")


@contextlib.contextmanager
def review_keymaps():
    """matplotlib's keymaps for the review window, restored on exit: our keys are taken out of every keymap, and
    quit (q), quit_all and the log-scale toggles (l, k, L) are switched off."""
    import matplotlib as mpl
    keymaps = {k: [x for x in v if x not in OUR_KEYS] for k, v in mpl.rcParams.items() if k.startswith("keymap.")}
    keymaps.update({k: [] for k in DROPPED_KEYMAPS if k in keymaps})
    with mpl.rc_context(keymaps):
        yield


class ReviewApp:
    """The review window. Everything but the event loop is plain methods, so it can be driven headless.

    Every action saves to review.csv first and changes the window's state only if the save worked; a failed save
    (or a bad value read back from review.csv) is shown in red under the status line until the next action."""

    def __init__(self, lab, ev: pd.DataFrame, pdir: Path, queue: list[str], pad_min: float = 90, start_at: int = 0,
                 rag_answers: dict | None = None):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, TextBox

        from .plots import HEIGHTS, display_kinds, legend_handles

        self.lab, self.pdir, self.queue = lab, pdir, queue
        self.ev = ev.set_index("id", drop=False)
        self.pad = pd.Timedelta(minutes=pad_min)
        self.rag_answers = rag_answers or {}
        self.i = start_at
        self.new_start = self.new_end = None
        self.new_kind = ""
        self.kinds = display_kinds(ev)
        self._loading = False
        self._marks: list = []

        self.fig = fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(6, 1, left=0.06, right=0.83, top=0.905, bottom=0.33, hspace=0.08,
                              height_ratios=HEIGHTS)
        first = fig.add_subplot(gs[0])
        self.axes = [first] + [fig.add_subplot(gs[k], sharex=first) for k in range(1, 6)]
        fig.legend(handles=legend_handles(), loc="upper center", ncol=5, fontsize=7, frameon=False,
                   bbox_to_anchor=(0.445, 0.965))  # two rows centred over the plot, so it never runs off an edge
        self.title = fig.text(0.06, 0.982, "", fontsize=12, color="#191919", va="center")
        self.status = fig.text(0.06, 0.285, "", fontsize=9, color="#191919", va="top", family="monospace")
        self.message = fig.text(0.06, 0.252, "", fontsize=8.5, color=ERROR, va="top", fontweight="bold")
        self.verdict_txt = fig.text(0.865, 0.265, "", fontsize=12, fontweight="bold", va="top", ha="left")  # right column, clear of the text under the plot
        self.logtxt = fig.text(0.06, 0.232, "", fontsize=7, color="#444444", va="top", family="monospace")
        fig.text(0.95, 0.982, "click: L=start R=end · 1 ok 2 wrong 3 unsure 4 exclude · n/b next/prev · [ ] { } nudge · r reset · Esc close",
                 fontsize=8, color="#666666", ha="right", va="center")

        fig.text(0.865, 0.905, "relabel as", fontsize=10, color="#191919", va="bottom")
        self.kind_radio = RadioButtons(fig.add_axes([0.86, 0.33, 0.13, 0.57]), self.kinds, active=0)
        for t in self.kind_radio.labels:
            t.set_fontsize(8.5)
        self.kind_radio.on_clicked(self._kind_clicked)
        fig.text(0.865, 0.315, "bold: the label's kind\nred: relabelled as", fontsize=8, color="#666666", va="top")

        def box(x, w):
            return fig.add_axes([x, 0.075, w, 0.035])
        self.note_box = TextBox(box(0.10, 0.62), "note ", textalignment="left")
        self.note_box.on_submit(self._note_submitted)
        self.goto_box = TextBox(box(0.80, 0.08), "go to ")
        self.goto_box.on_submit(self._goto_submitted)

        self.buttons = []
        specs = [("◀ prev (b)", lambda _: self.step(-1)), ("next (n) ▶", lambda _: self.step(1)),
                 ("✓ ok (1)", lambda _: self.verdict("ok")), ("✗ wrong (2)", lambda _: self.verdict("wrong")),
                 ("? unsure (3)", lambda _: self.verdict("unsure")), ("⊘ exclude (4)", lambda _: self.verdict("exclude")),
                 ("reset times (r)", lambda _: self.reset_times()),
                 ("clear verdict (0)", lambda _: self.verdict("", advance=False))]
        w, gap, x = 0.1, 0.0129, 0.06
        for label, cb in specs:
            b = Button(fig.add_axes([x, 0.02, w, 0.04]), label, color="#f2f2f2", hovercolor="#dddddd")
            b.on_clicked(cb)
            self.buttons.append(b)
            x += w + gap

        fig.canvas.mpl_connect("button_press_event", self._on_click)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.show(self.i)

    # ----------------------------------------------------------------- state

    @property
    def eid(self) -> str:
        return self.queue[self.i]

    @property
    def event(self) -> pd.Series:
        return self.ev.loc[self.eid]

    def row(self) -> pd.Series:
        """This event's live review.csv row (never an orphan row that reuses its id); blank if there is none."""
        from .plots import REVIEW_FIELDS, get_review
        try:
            r = get_review(self.pdir, self.eid, _fmt_time(self.event.start))
        except FileNotFoundError:
            r = None
        return r if r is not None else pd.Series({c: "" for c in REVIEW_FIELDS})

    def _save(self, **fields) -> bool:
        """Save to review.csv. On failure show why in the window and return False (nothing in memory changes)."""
        from .plots import set_review
        try:
            set_review(self.pdir, self.eid, _fmt_time(self.event.start), **fields)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            self.say(f"not saved: {exc.args[0] if exc.args else exc}")
            return False
        return True

    def say(self, text: str) -> None:
        """Show `text` in red under the status line (cleared by the next action); also printed."""
        self.message.set_text(textwrap.shorten(text, 160, placeholder=" ...") if text else "")
        if text:
            print(f"{self.eid}: {text}", flush=True)
        self.fig.canvas.draw_idle()

    # ----------------------------------------------------------------- actions

    def show(self, i: int) -> None:
        import matplotlib.dates as mdates

        from .plots import TZ, _caption, draw_axes

        self.i = max(0, min(i, len(self.queue) - 1))
        e, r = self.event, self.row()
        self.message.set_text("")
        bad = []
        for col in ("new_start", "new_end"):
            try:
                setattr(self, col, _parse_time(r.get(col, "")))
            except ValueError as exc:
                setattr(self, col, None)
                bad.append(f"{col} in review.csv: {exc} (ignored; set it again or press r)")
        lo = min(t for t in (e.start, self.new_start) if t is not None)
        hi = max(t for t in (e.end, self.new_end) if t is not None)
        self.t0, self.t1 = lo - self.pad, hi + self.pad
        for ax in self.axes:
            ax.cla()
        self._marks = []
        draw_axes(self.axes, self.lab, self.t0, self.t1, focus=(e.start, e.end, e.id))
        for t in self.axes[3].texts:  # the threshold tag at the plot's right edge would run into the relabel list
            if t.get_text().startswith(" Heat-Ex Top wet"):
                t.set_text(" HX-Top\n wet")
        for ax in self.axes:  # the panels are short in this window: smaller axis labels keep them apart
            ax.yaxis.label.set_size(8)

        def coord(x, y):
            return f"{mdates.num2date(x, tz=TZ):%Y-%m-%d %H:%M} CT   y={y:.4g}"
        for ax in self.axes:
            ax.format_coord = coord
            if ax is not self.axes[-1]:
                ax.tick_params(labelbottom=False)
        flag = "   ⚑ needs confirmation" if e.needs_confirmation else ""
        self.title.set_text(f"[{self.i + 1}/{len(self.queue)}]  {e.id}  {e.load}  {e.kind}{flag}")
        # text under the plot is kept narrower than the plot (and short enough to clear the note box):
        # why the event is flagged (the RAG question and answer) first, then the logbook lines
        why = flag_lines(flag_reasons(self.lab, e.id, self.rag_answers), width=135) if e.needs_confirmation else []
        cap = _caption(self.lab, self.t0, self.t1, {e.id}, width=135, limit=5)
        self.logtxt.set_text("\n".join((why + cap)[:CAPTION_LINES]))
        self.new_kind = r.get("new_kind", "")
        if self.new_kind and self.new_kind not in self.kinds:
            bad.append(f"new_kind in review.csv: {self.new_kind!r} is not a kind (ignored)")
            self.new_kind = ""
        self._loading = True
        self.note_box.set_val(r.get("note", ""))
        self.kind_radio.set_active(self.kinds.index(self.new_kind or e.kind))
        self._loading = False
        self._refresh()
        if bad:
            self.say("; ".join(bad))
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and hasattr(tb, "update"):
            tb.update()  # "home" returns to this event's view, not the first one's

    def _status_lines(self, e: pd.Series) -> list[str]:
        ns, ne = self.new_start or e.start, self.new_end or e.end
        first = f"label {e.start:%m-%d %H:%M} - {e.end:%m-%d %H:%M}  ({(e.end - e.start) / ONE_MIN:.0f} min)"
        if self.new_start is not None or self.new_end is not None:
            first += f"   ->   new {ns:%m-%d %H:%M} - {ne:%m-%d %H:%M}  ({(ne - ns) / ONE_MIN:.0f} min)"
        if self.new_kind:
            first += f"   relabelled: {e.kind} -> {self.new_kind}"
        return [first, textwrap.shorten(e.summary, 115)]

    def _refresh(self) -> None:
        """Redraw the proposed edges and the status lines (cheap: no full replot)."""
        for m in self._marks:
            m.remove()
        e, r = self.event, self.row()
        self._marks = draw_proposed(self.axes, self.new_start, self.new_end, (e.start, e.end))
        self.status.set_text("\n".join(self._status_lines(e)))
        for k, t in zip(self.kinds, self.kind_radio.labels):
            t.set_fontweight("bold" if k == e.kind else "normal")  # red alone marks the relabel: bold would not fit
            t.set_color(PROPOSED if k == self.new_kind else "#191919")
        v = r.verdict
        self.verdict_txt.set_text("EXCLUDED\nwill be dropped" if v == "exclude" else
                                  f"verdict: {v}" if v else "no verdict")
        self.verdict_txt.set_color(VERDICT_COLOR.get(v, "#666666"))
        self.fig.canvas.draw_idle()

    def set_time(self, which: str, t: pd.Timestamp) -> bool:
        """Move the label's start or end to `t` (rounded to the minute) and save it. For a logbook mention (start ==
        end), a start set past the end (or an end before the start) carries the other edge along, keeping the
        proposed duration (at least 1 min). Otherwise a click that would put the start at or after the end is
        refused with a message in the window. Returns whether it was saved."""
        self.say("")
        e = self.event
        t = t.round("min")
        ns = (t if which == "start" else self.new_start) or e.start
        ne = (t if which == "end" else self.new_end) or e.end
        if ns >= ne:
            if not _is_mention(e):
                other = f"end {ne:%m-%d %H:%M}" if which == "start" else f"start {ns:%m-%d %H:%M}"
                self.say(f"{which} {t:%m-%d %H:%M} would not be before the {other}: not saved "
                         f"(move the {'end' if which == 'start' else 'start'} first, or press r)")
                return False
            cur_s, cur_e = self.new_start or e.start, self.new_end or e.end
            dur = max(cur_e - cur_s, ONE_MIN)
            if which == "start":
                ne = t + dur
            else:
                ns = t - dur
        ns = None if ns == e.start else ns
        ne = None if ne == e.end else ne
        if not self._save(new_start=_fmt_time(ns), new_end=_fmt_time(ne)):
            return False
        self.new_start, self.new_end = ns, ne
        self._refresh()
        return True

    def nudge(self, which: str, minutes: int) -> bool:
        cur = (self.new_start or self.event.start) if which == "start" else (self.new_end or self.event.end)
        return self.set_time(which, cur + minutes * ONE_MIN)

    def reset_times(self) -> None:
        self.say("")
        if self._save(new_start="", new_end=""):
            self.new_start = self.new_end = None
            self._refresh()

    def _put_dot(self, kind: str) -> None:
        if self.kind_radio.value_selected != kind:
            self._loading = True
            self.kind_radio.set_active(self.kinds.index(kind))
            self._loading = False

    def set_kind(self, kind: str) -> bool:
        """Relabel the event as `kind` (its own kind clears the relabel) and save it. On failure the radio dot goes
        back to the event's current kind. Returns whether it was saved."""
        self.say("")
        e = self.event
        current = self.new_kind or e.kind
        new = "" if kind == e.kind else kind
        if kind not in self.kinds:
            self.say(f"unknown kind {kind!r}: not saved")
            ok = False
        else:
            ok = self._save(new_kind=new)
        if not ok:
            self._put_dot(current)
            self._refresh()
            return False
        self.new_kind = new
        self._put_dot(kind)  # keep the dot in step when called from code
        print(f"{self.eid}: {'kind back to ' + kind if not new else 'relabelled ' + e.kind + ' -> ' + kind}",
              flush=True)
        self._refresh()
        return True

    def _kind_clicked(self, label: str) -> None:
        if not self._loading:
            self.set_kind(label)

    def verdict(self, v: str, advance: bool = True) -> bool:
        """Save the verdict `v` (blank clears it) with the note, and move to the next event (if `advance` and there
        is one). Times and kind are saved as they change, so they are not written again here."""
        self.say("")
        if not self._save(verdict=v, note=self.note_box.text.strip()):
            return False
        moved = ""
        if self.new_start is not None or self.new_end is not None:
            moved = f" (new {_fmt_time(self.new_start) or 'same'} -> {_fmt_time(self.new_end) or 'same'})"
        if self.new_kind:
            moved += f" as {self.new_kind}"
        print(f"{self.eid}: {v or 'verdict cleared'}{moved}", flush=True)
        if advance and self.i < len(self.queue) - 1:
            self.show(self.i + 1)
        else:
            self._refresh()
            if advance:
                self.say(f"{v or 'verdict cleared'}: saved. That was the last event in this queue.")
        return True

    def step(self, d: int) -> None:
        self.say("")
        if 0 <= self.i + d < len(self.queue):
            self.show(self.i + d)
        else:
            self.say("this is the " + ("last" if d > 0 else "first") + " event in this queue")

    def goto(self, eid: str) -> bool:
        self.say("")
        eid = eid.strip().upper()
        if eid in self.queue:
            self.show(self.queue.index(eid))
            return True
        self.say(f"{eid} is not in this review queue")
        return False

    # ----------------------------------------------------------------- events

    def _typing(self) -> bool:
        return self.note_box.capturekeystrokes or self.goto_box.capturekeystrokes

    def _note_submitted(self, text: str) -> None:
        if not self._loading:
            self.say("")
            self._save(note=text.strip())

    def _goto_submitted(self, text: str) -> None:
        if text.strip() and self.goto(text):
            self.goto_box.set_val("")

    def _on_click(self, event) -> None:
        tb = getattr(self.fig.canvas, "toolbar", None)
        if event.inaxes not in self.axes or event.xdata is None or (tb is not None and getattr(tb, "mode", "")):
            return
        import matplotlib.dates as mdates

        from .plots import TZ
        t = pd.Timestamp(mdates.num2date(event.xdata, tz=TZ))
        if event.button == 1:
            self.set_time("start", t)
        elif event.button == 3:
            self.set_time("end", t)

    def close(self) -> None:
        import matplotlib.pyplot as plt
        plt.close(self.fig)

    def _on_key(self, event) -> None:
        if event.key == "escape" and self._typing():  # leave the box; the note saves on stop_typing
            for b in (self.note_box, self.goto_box):
                if b.capturekeystrokes:
                    b.stop_typing()
            return
        if self._typing() or event.key not in OUR_KEYS:
            return
        k = event.key
        if k == "escape":
            self.close()
        elif k in VERDICT_KEYS:
            self.verdict(VERDICT_KEYS[k])
        elif k == "0":
            self.verdict("", advance=False)
        elif k in ("n", "right"):
            self.step(1)
        elif k in ("b", "left"):
            self.step(-1)
        elif k in "[]":
            self.nudge("start", -1 if k == "[" else 1)
        elif k in "{}":
            self.nudge("end", -1 if k == "{" else 1)
        elif k == "r":
            self.reset_times()


def _done(ev: pd.DataFrame, review: pd.DataFrame) -> pd.Series:
    """True for the events with a verdict in their live review.csv row (matched on id and start, so an orphan row
    that reuses an id does not count)."""
    from .plots import reviewed
    done = reviewed(review)
    return pd.Series([(i, _fmt_time(t)) in done for i, t in zip(ev.id, ev.start)], index=ev.index, dtype=bool)


def build_queue(ev: pd.DataFrame, review: pd.DataFrame, ids=None, todo=False, flagged=False, category=None) -> list[str]:
    sel = ev
    if ids:
        want = [i.upper() for i in ids]
        missing = sorted(set(want) - set(ev.id))
        if missing:
            raise SystemExit(f"not events in these loads: {', '.join(missing)}")
        sel = ev[ev.id.isin(want)]
    if category:
        sel = sel[sel.category.isin(CATEGORIES[category])]
    if flagged:
        sel = sel[sel.needs_confirmation]
    if todo:
        sel = sel[~_done(sel, review)]
    return list(sel.id)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.labels.review", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="review only these event ids")
    ap.add_argument("--todo", action="store_true", help="only events without a verdict")
    ap.add_argument("--flagged", action="store_true", help="only events flagged as needing confirmation")
    ap.add_argument("--category", choices=sorted(CATEGORIES), help="only this kind of event")
    ap.add_argument("--go", metavar="ID", help="open at this event (default: the first without a verdict)")
    ap.add_argument("--pad", type=float, default=90, help="minutes shown either side of the label (default 90)")
    ap.add_argument("--data-root", help="Data_Analaysis folder (default: ../Data_Analaysis or $FRIDGE_TWIN_DATA)")
    ap.add_argument("--loads", nargs="+", default=list(DEFAULT_LOADS))
    ap.add_argument("--out", default=str(REPO / "outputs" / "labels"))
    args = ap.parse_args(argv)

    import matplotlib.pyplot as plt

    from . import window
    from .plots import _write_review, events, read_review
    plt.switch_backend(window._interactive_backend())

    out = Path(args.out)
    pdir = out / "plots"
    print("building labels ...", flush=True)
    lab = build(S.data_root(args.data_root), loads=args.loads, cache_dir=out / ".cache")
    ev = events(lab)
    pdir.mkdir(parents=True, exist_ok=True)
    _write_review(pdir, ev)  # bring review.csv in line with the current labels; typed fields are kept
    review = read_review(pdir, live=True)

    queue = build_queue(ev, review, args.ids, args.todo, args.flagged, args.category)
    if not queue:
        print("nothing to review with these filters")
        return 0
    if args.go:
        if args.go.upper() not in queue:
            raise SystemExit(f"{args.go} is not in the review queue")
        start = queue.index(args.go.upper())
    else:
        done = _done(ev, review)
        done_ids = set(ev.id[done])
        start = next((k for k, i in enumerate(queue) if i not in done_ids), 0)

    from .plots import kind_glossary
    print(kind_glossary(), "", sep="\n", flush=True)
    print(f"{len(queue)} events to review; saving to {pdir / 'review.csv'}", flush=True)
    with review_keymaps():  # q, l, k off while the window is open; the global keymaps come back afterwards
        app = ReviewApp(lab, ev, pdir, queue, pad_min=args.pad, start_at=start,
                        rag_answers=load_rag_answers(out))  # keep: mpl holds callbacks weakly
        plt.show()
        del app

    r = read_review(pdir, live=True)
    q = ev[ev.id.isin(queue)]
    r = r.merge(pd.DataFrame(dict(id=q.id, start=q.start.map(_fmt_time))), on=["id", "start"])
    print(f"review.csv: {(r.verdict != '').sum()}/{len(queue)} with a verdict "
          f"({', '.join(f'{v} {n}' for v, n in r.verdict[r.verdict != ''].value_counts().items()) or 'none'}), "
          f"{((r.new_start != '') | (r.new_end != '')).sum()} with corrected times, {(r.new_kind != '').sum()} relabelled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
