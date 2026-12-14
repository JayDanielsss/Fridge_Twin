"""Interactive label review: step through the labelled events, correct their times, confirm or reject them.

    python -m fridge_twin.labels.review                  # every event, starting at the first without a verdict
    python -m fridge_twin.labels.review --todo           # only events without a verdict yet
    python -m fridge_twin.labels.review --flagged        # only events flagged "needs confirmation"
    python -m fridge_twin.labels.review --category fill  # fill | boiloff | non_fill | mention
    python -m fridge_twin.labels.review F001 F002 B04    # just these events
    python -m fridge_twin.labels.review --go F047        # everything, opening at F047

Everything is saved to `<out>/plots/review.csv` as you go (the same file the review plots write, and
regenerating the plots keeps it): `verdict` (ok / wrong / unsure / exclude), `note`, `new_start` / `new_end`
when you move the label's edges, and `new_kind` when you relabel the event. The labelling pipeline does not apply the corrected times yet.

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
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

from .. import sources as S
from .pipeline import DEFAULT_LOADS, build

REPO = Path(__file__).resolve().parents[2]
FMT = "%Y-%m-%d %H:%M"
PROPOSED = "#d03b3b"
VERDICT_COLOR = {"ok": "#008a17", "wrong": "#d03b3b", "unsure": "#c77c00", "exclude": "#6a4ce2", "": "#666666"}
CATEGORIES = {"fill": ("top_up", "cold_fill"), "boiloff": ("boiloff",), "non_fill": ("non_fill",),
              "mention": ("mention",)}
OUR_KEYS = {"1", "2", "3", "4", "x", "0", "n", "b", "left", "right", "[", "]", "{", "}", "r", "escape"}
VERDICT_KEYS = {"1": "ok", "2": "wrong", "3": "unsure", "4": "exclude", "x": "exclude"}
MIN = pd.Timedelta(minutes=1)
FILL_KINDS = [f"{t} ({m})" for t in ("top_up", "cold_fill") for m in ("hold", "production")]


def relabel_kinds(ev: pd.DataFrame) -> list[str]:
    """The kinds an event can be relabelled as: fills (type and mode), boil-off, the non-fill kinds, and any other
    kind present (e.g. logbook_unmatched), so every event's own kind is in the list."""
    from .plots import REVIEW_KINDS
    kinds = FILL_KINDS + ["boiloff"] + list(REVIEW_KINDS)
    return kinds + [k for k in dict.fromkeys(ev.kind) if k not in kinds]


def _t(s: str) -> pd.Timestamp | None:
    return S.central(s) if s else None


def _s(t: pd.Timestamp | None) -> str:
    return "" if t is None else f"{t:{FMT}}"


class ReviewApp:
    """The review window. Everything but the event loop is plain methods, so it can be driven headless."""

    def __init__(self, lab, ev: pd.DataFrame, pdir: Path, queue: list[str], pad_min: float = 90, start_at: int = 0):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, TextBox

        from .plots import HEIGHTS, legend_handles

        self.lab, self.pdir, self.queue = lab, pdir, queue
        self.ev = ev.set_index("id", drop=False)
        self.pad = pd.Timedelta(minutes=pad_min)
        self.i = start_at
        self.new_start = self.new_end = None
        self.new_kind = ""
        self.kinds = relabel_kinds(ev)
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
        self.verdict_txt = fig.text(0.865, 0.265, "", fontsize=12, fontweight="bold", va="top", ha="left")  # right column, clear of the text under the plot
        self.logtxt = fig.text(0.06, 0.235, "", fontsize=7, color="#444444", va="top", family="monospace")
        fig.text(0.95, 0.982, "click: L=start R=end · 1 ok 2 wrong 3 unsure 4 exclude · n/b next/prev · [ ] { } nudge · r reset · Esc close",
                 fontsize=8, color="#666666", ha="right", va="center")

        fig.text(0.865, 0.905, "relabel as", fontsize=10, color="#191919", va="bottom")
        self.kind_radio = RadioButtons(fig.add_axes([0.86, 0.33, 0.13, 0.57]), self.kinds, active=0)
        for t in self.kind_radio.labels:
            t.set_fontsize(8.5)
        self.kind_radio.on_clicked(self._kind_clicked)
        fig.text(0.865, 0.315, "bold: the label's kind\nred: relabelled as", fontsize=8, color="#666666", va="top")

        def box(x, w, label):
            return fig.add_axes([x, 0.075, w, 0.035]), label
        ax, _ = box(0.10, 0.62, "")
        self.note_box = TextBox(ax, "note ", textalignment="left")
        self.note_box.on_submit(self._note_submitted)
        ax, _ = box(0.80, 0.08, "")
        self.goto_box = TextBox(ax, "go to ")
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
        from .plots import read_review
        r = read_review(self.pdir)
        hit = r[(r.id == self.eid) & (r.start == _s(self.event.start))]
        return hit.iloc[0] if len(hit) else pd.Series({"verdict": "", "note": "", "new_start": "", "new_end": ""})

    def _save(self, **fields) -> None:
        from .plots import set_review
        set_review(self.pdir, self.eid, _s(self.event.start), **fields)

    # ----------------------------------------------------------------- actions

    def show(self, i: int) -> None:
        import matplotlib.dates as mdates

        from .plots import TZ, _caption, draw_axes

        self.i = max(0, min(i, len(self.queue) - 1))
        e, r = self.event, self.row()
        self.new_start, self.new_end = _t(r.new_start), _t(r.new_end)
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
        # text under the plot is kept narrower than the plot (and short enough to clear the note box)
        cap = _caption(self.lab, self.t0, self.t1, {e.id}, width=135, limit=5)
        self.logtxt.set_text("\n".join(cap[:7]))
        self.new_kind = r.get("new_kind", "")
        self._loading = True
        self.note_box.set_val(r.note)
        self.kind_radio.set_active(self.kinds.index(self.new_kind or e.kind))
        self._loading = False
        self._refresh()
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and hasattr(tb, "update"):
            tb.update()  # "home" returns to this event's view, not the first one's

    def _refresh(self) -> None:
        """Redraw the proposed edges and the status lines (cheap: no full replot)."""
        for m in self._marks:
            m.remove()
        self._marks = []
        e, r = self.event, self.row()
        top = self.axes[0]
        for t, word in ((self.new_start, "new start"), (self.new_end, "new end")):
            if t is None:
                continue
            for ax in self.axes:
                self._marks.append(ax.axvline(t, color=PROPOSED, lw=1.6, zorder=4))
            self._marks.append(top.text(t, 3.45, f" {word} {t:%H:%M}", color=PROPOSED, fontsize=8,
                                        fontweight="bold", va="top", clip_on=True))
        ns, ne = self.new_start or e.start, self.new_end or e.end
        if self.new_start is not None or self.new_end is not None:
            for ax in self.axes[1:]:
                self._marks.append(ax.axvspan(ns, ne, facecolor="none", edgecolor=PROPOSED, lw=0, hatch="\\\\",
                                              alpha=0.35, zorder=0.7))
        changed = "" if self.new_start is None and self.new_end is None else \
            f"   ->   new {ns:%m-%d %H:%M} - {ne:%m-%d %H:%M}  ({(ne - ns) / MIN:.0f} min)"
        self.status.set_text(f"label {e.start:%m-%d %H:%M} - {e.end:%m-%d %H:%M}  ({(e.end - e.start) / MIN:.0f} min)"
                             f"{changed}\n{textwrap.shorten(e.summary, 115)}")
        if self.new_kind:
            self.status.set_text(self.status.get_text().split("\n")[0] + f"   relabelled: {e.kind} -> {self.new_kind}"
                                 + "\n" + self.status.get_text().split("\n", 1)[1])
        for k, t in zip(self.kinds, self.kind_radio.labels):
            own = k == e.kind
            t.set_fontweight("bold" if own else "normal")  # red alone marks the relabel: bold would not fit
            t.set_color(PROPOSED if k == self.new_kind else "#191919")
        v = r.verdict
        self.verdict_txt.set_text("EXCLUDED\nwill be dropped" if v == "exclude" else
                                  f"verdict: {v}" if v else "no verdict")
        self.verdict_txt.set_color(VERDICT_COLOR.get(v, "#666666"))
        self.fig.canvas.draw_idle()

    def set_time(self, which: str, t: pd.Timestamp) -> None:
        """Move the label's start or end to `t` (rounded to the minute) and save it."""
        e = self.event
        t = t.round("min")
        own = e.start if which == "start" else e.end
        val = None if t == own else t
        ns = val if which == "start" else self.new_start
        ne = val if which == "end" else self.new_end
        if (ns or e.start) >= (ne or e.end):
            print(f"{e.id}: start must be before end, ignored", flush=True)
            return
        self.new_start, self.new_end = ns, ne
        self._save(new_start=_s(ns), new_end=_s(ne))
        self._refresh()

    def nudge(self, which: str, minutes: int) -> None:
        cur = (self.new_start or self.event.start) if which == "start" else (self.new_end or self.event.end)
        self.set_time(which, cur + minutes * MIN)

    def reset_times(self) -> None:
        self.new_start = self.new_end = None
        self._save(new_start="", new_end="")
        self._refresh()

    def set_kind(self, kind: str) -> None:
        """Relabel the event as `kind` (its own kind clears the relabel) and save it."""
        if kind not in self.kinds:
            raise ValueError(f"unknown kind {kind!r}; one of {self.kinds}")
        self.new_kind = "" if kind == self.event.kind else kind
        self._save(new_kind=self.new_kind)
        if self.kind_radio.value_selected != kind:  # keep the dot in step when called from code
            self._loading = True
            self.kind_radio.set_active(self.kinds.index(kind))
            self._loading = False
        print(f"{self.eid}: {'kind back to ' + kind if not self.new_kind else 'relabelled ' + self.event.kind + ' -> ' + kind}",
              flush=True)
        self._refresh()

    def _kind_clicked(self, label: str) -> None:
        if not self._loading:
            self.set_kind(label)

    def verdict(self, v: str, advance: bool = True) -> None:
        self._save(verdict=v, note=self.note_box.text.strip(), new_start=_s(self.new_start), new_end=_s(self.new_end),
                   new_kind=self.new_kind)
        moved = ""
        if self.new_start is not None or self.new_end is not None:
            moved = f" (new {_s(self.new_start) or 'same'} -> {_s(self.new_end) or 'same'})"
        if self.new_kind:
            moved += f" as {self.new_kind}"
        print(f"{self.eid}: {v or 'verdict cleared'}{moved}", flush=True)
        if advance and self.i < len(self.queue) - 1:
            self.show(self.i + 1)
        else:
            self._refresh()

    def step(self, d: int) -> None:
        if 0 <= self.i + d < len(self.queue):
            self.show(self.i + d)

    def goto(self, eid: str) -> bool:
        eid = eid.strip().upper()
        if eid in self.queue:
            self.show(self.queue.index(eid))
            return True
        print(f"{eid} is not in this review queue", flush=True)
        return False

    # ----------------------------------------------------------------- events

    def _typing(self) -> bool:
        return self.note_box.capturekeystrokes or self.goto_box.capturekeystrokes

    def _note_submitted(self, text: str) -> None:
        if not self._loading:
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
        done = set(review[review.verdict != ""].id)
        sel = sel[~sel.id.isin(done)]
    return list(sel.id)


def _free_our_keys() -> None:
    import matplotlib as mpl
    for k in [k for k in mpl.rcParams if k.startswith("keymap.")]:
        mpl.rcParams[k] = [x for x in mpl.rcParams[k] if x not in OUR_KEYS]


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

    from .plots import _write_review, events, read_review
    plt.switch_backend("macosx" if sys.platform == "darwin" else "TkAgg")
    _free_our_keys()

    out = Path(args.out)
    pdir = out / "plots"
    print("building labels ...", flush=True)
    lab = build(S.data_root(args.data_root), loads=args.loads, cache_dir=out / ".cache")
    ev = events(lab)
    pdir.mkdir(parents=True, exist_ok=True)
    _write_review(pdir, ev)  # bring review.csv in line with the current labels; typed fields are kept
    review = read_review(pdir)

    queue = build_queue(ev, review, args.ids, args.todo, args.flagged, args.category)
    if not queue:
        print("nothing to review with these filters")
        return 0
    if args.go:
        if args.go.upper() not in queue:
            raise SystemExit(f"{args.go} is not in the review queue")
        start = queue.index(args.go.upper())
    else:
        done = set(review[review.verdict != ""].id)
        start = next((k for k, i in enumerate(queue) if i not in done), 0)

    print(f"{len(queue)} events to review; saving to {pdir / 'review.csv'}", flush=True)
    app = ReviewApp(lab, ev, pdir, queue, pad_min=args.pad, start_at=start)  # keep: mpl holds callbacks weakly
    plt.show()
    del app

    r = read_review(pdir)
    r = r[r.id.isin(queue)]
    print(f"review.csv: {(r.verdict != '').sum()}/{len(queue)} with a verdict "
          f"({', '.join(f'{v} {n}' for v, n in r.verdict[r.verdict != ''].value_counts().items()) or 'none'}), "
          f"{((r.new_start != '') | (r.new_end != '')).sum()} with corrected times, {(r.new_kind != '').sum()} relabelled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
