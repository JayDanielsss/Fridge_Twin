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
  d                     show the definitions window (event-id letters and every label kind; it also opens at start)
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
OUR_KEYS = {"1", "2", "3", "4", "x", "0", "n", "b", "left", "right", "[", "]", "{", "}", "r", "d", "escape"}
VERDICT_KEYS = {"1": "ok", "2": "wrong", "3": "unsure", "4": "exclude", "x": "exclude"}
# matplotlib's default keys that would close the window (q) or wreck the panels (log scale) are switched off too
DROPPED_KEYMAPS = ("keymap.quit", "keymap.quit_all", "keymap.xscale", "keymap.yscale")
ONE_MIN = pd.Timedelta(minutes=1)
CAPTION_LINES = 8  # at most this many lines of text under the plot (flag reasons first, then the logbook lines)
STATUS_LINES, MESSAGE_LINES = 3, 2  # room kept for the status and the red message, so the plot does not jump
HINT = ("click: L = new start, R = new end  ·  1 ok  2 wrong  3 unsure  4 exclude  0 no verdict  ·  n / b next / prev"
        "  ·  [ ] { } nudge  ·  r reset  ·  d definitions  ·  Esc close")
# layout, in points: the window is laid out from these on open and on every resize, so text never collides
PAD, GAP = 8, 6                # window edge margin; gap between stacked items
BUTTON_H, BOX_H = 24, 18       # buttons row; note / go-to row
RADIO_W, RADIO_GAP = 135, 50   # "relabel as" column; room between the plot and it (the plot's right-edge tags)
MIN_PLOT = 300                 # the six panels get at least this much height; the caption shrinks first
PANEL_GAP = 12                 # between panels: room for the tick labels at the panels' edges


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


def _clipped_bbox(t, renderer):
    """The part of text `t` that is drawn, in pixels: its extent cut to its clip box (an axes' text is clipped to
    the axes), or None if nothing of it shows."""
    from matplotlib.transforms import Bbox
    if not t.get_visible() or not t.get_text().strip():
        return None
    bb = t.get_window_extent(renderer)
    clip = t.get_clip_box() if t.get_clip_on() else None
    if clip is not None:
        bb = Bbox.intersection(bb, clip)
    return bb if bb is not None and bb.width > 0 and bb.height > 0 else None


def overlapping_texts(fig) -> list[tuple[str, str]]:
    """Every pair of drawn texts in `fig` whose extents overlap, and every text that runs into an axes it is not
    part of (a panel, a box, a button, the relabel list), as (text, other) strings; [] when the layout is clean.
    Tick labels count only inside their axis' span. Used by the tests to check the review window."""
    from matplotlib.axis import Tick
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    every_tick = {id(x) for tick in fig.findobj(Tick) for x in (tick.label1, tick.label2)}
    drawn = {id(x) for ax in fig.axes if ax.get_visible() for axis in (ax.xaxis, ax.yaxis)
             for tick in axis._update_ticks() for x in (tick.label1, tick.label2)}  # the ticks inside the view
    items = []
    for t in fig.findobj(Text):
        if id(t) in every_tick and id(t) not in drawn:
            continue
        bb = _clipped_bbox(t, r)
        if bb is None:
            continue
        items.append((t, bb.shrunk(0.98, 0.9)))  # a hair of slack: glyph boxes touch without ink touching
    out = []
    for i, (a, ba) in enumerate(items):
        for b, bb in items[i + 1:]:
            if ba.overlaps(bb):
                out.append((a.get_text(), b.get_text()))
    for t, bb in items:
        for ax in fig.axes:
            if ax is t.axes or not ax.get_visible():
                continue
            if t.axes is not None and (ax in t.axes.get_shared_x_axes().get_siblings(t.axes)):
                if not bb.overlaps(ax.bbox):  # a panel's tick labels never reach the next panel's box
                    continue
            if bb.overlaps(ax.bbox):
                out.append((t.get_text(), f"axes at {tuple(round(v, 3) for v in ax.get_position().bounds)}"))
    return out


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
        self.gs = fig.add_gridspec(6, 1, left=0.06, right=0.83, top=0.9, bottom=0.33, hspace=0.08,
                                   height_ratios=HEIGHTS)
        first = fig.add_subplot(self.gs[0])
        self.axes = [first] + [fig.add_subplot(self.gs[k], sharex=first) for k in range(1, 6)]
        self.legend = fig.legend(handles=legend_handles(), loc="upper center", ncol=5, fontsize=7, frameon=False)
        # every text below is placed in points by _layout (on open and on every resize), so nothing overlaps
        self.title = fig.text(0, 0, "", fontsize=12, color="#191919", va="top")
        self.hint = fig.text(0, 0, HINT, fontsize=8, color="#666666", va="top")
        mono = dict(va="top", family="monospace")
        self.status = fig.text(0, 0, "", fontsize=9, color="#191919", **mono)
        self.message = fig.text(0, 0, "", fontsize=8.5, color=ERROR, fontweight="bold", **mono)
        self.logtxt = fig.text(0, 0, "", fontsize=7, color="#444444", **mono)
        self._raw = {"status": [], "message": [], "log": []}
        self.relabel_hdr = fig.text(0, 0, "relabel as", fontsize=10, color="#191919", va="bottom")
        self.kind_radio = RadioButtons(fig.add_axes([0.86, 0.33, 0.13, 0.57]), self.kinds, active=0)
        for t in self.kind_radio.labels:
            t.set_fontsize(8.5)
        self.kind_radio.on_clicked(self._kind_clicked)
        self.kind_key = fig.text(0, 0, "bold: the label's kind\nred: relabelled as", fontsize=8, color="#666666",
                                 va="top")
        self.verdict_txt = fig.text(0, 0, "", fontsize=12, fontweight="bold", va="top", ha="left")

        self.note_box = TextBox(fig.add_axes([0.1, 0.075, 0.6, 0.035]), "note ", textalignment="left")
        self.note_box.on_submit(self._note_submitted)
        self.goto_box = TextBox(fig.add_axes([0.8, 0.075, 0.08, 0.035]), "go to ")
        self.goto_box.on_submit(self._goto_submitted)

        self.buttons = []
        specs = [("◀ prev (b)", lambda _: self.step(-1)), ("next (n) ▶", lambda _: self.step(1)),
                 ("✓ ok (1)", lambda _: self.verdict("ok")), ("✗ wrong (2)", lambda _: self.verdict("wrong")),
                 ("? unsure (3)", lambda _: self.verdict("unsure")), ("⊘ exclude (4)", lambda _: self.verdict("exclude")),
                 ("reset times (r)", lambda _: self.reset_times()),
                 ("no verdict (0)", lambda _: self.verdict("", advance=False)),
                 ("definitions (d)", lambda _: self.show_definitions())]
        for label, cb in specs:
            b = Button(fig.add_axes([0, 0.02, 0.1, 0.04]), label, color="#f2f2f2", hovercolor="#dddddd")
            b.label.set_fontsize(8.5)
            b.on_clicked(cb)
            self.buttons.append(b)
        self._defs_fig = None
        self._decor = None  # points taken by the panels' tick labels and axis labels (left, bottom), once measured

        fig.canvas.mpl_connect("button_press_event", self._on_click)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        fig.canvas.mpl_connect("resize_event", lambda _: self._layout())
        self._layout()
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
        self._raw["message"] = [text] if text else []
        self._place_texts()
        if text:
            print(f"{self.eid}: {text}", flush=True)
        self.fig.canvas.draw_idle()

    # ----------------------------------------------------------------- layout

    def _renderer(self):
        c = self.fig.canvas
        return c.get_renderer() if hasattr(c, "get_renderer") else self.fig._get_renderer()

    def _pt(self, px: float) -> float:
        return px * 72 / self.fig.dpi

    def _layout(self) -> None:
        """Place every part of the window in points from its current size, so text never runs into the plot or
        into other text, whatever the window's size (called on open and on every resize). From the top: title,
        key hint, legend, plot; from the bottom: buttons, note / go-to boxes, the text block (status, red message,
        flag reasons and logbook lines), the time axis; on the right: the relabel list, the kind key, the verdict.
        The text block is wrapped to the plot's width; on a short window its logbook lines are cut first."""
        fig = self.fig
        W, H = fig.get_size_inches() * 72
        fx, fy = (lambda pt: pt / W), (lambda pt: pt / H)
        left_decor, bottom_decor = self._decor or (62.0, 34.0)
        left = PAD + left_decor
        radio_x = W - PAD - RADIO_W
        right = radio_x - RADIO_GAP

        # top
        self.title.set_position((fx(left), 1 - fy(PAD)))
        hint_top = PAD + 12 * 1.25 + 3
        self.hint.set_text(HINT)
        chars = max(30, int((W - left - PAD) / (0.5 * 8)))
        if len(HINT) > chars:
            self.hint.set_text(textwrap.fill(HINT, chars))
        self.hint.set_position((fx(left), 1 - fy(hint_top)))
        legend_top = hint_top + (self.hint.get_text().count("\n") + 1) * 8 * 1.25 + 3
        self.legend.set_bbox_to_anchor(((left + right) / 2 / W, 1 - fy(legend_top)), transform=fig.transFigure)
        plot_top = legend_top + self._pt(self.legend.get_window_extent(self._renderer()).height) + GAP

        # bottom
        box_y = PAD + BUTTON_H + GAP
        text_bottom = box_y + BOX_H + GAP
        fixed = STATUS_LINES * 9 * 1.25 + MESSAGE_LINES * 8.5 * 1.25 + 2 * 3
        room = H - plot_top - MIN_PLOT - bottom_decor - GAP - text_bottom - fixed
        caption_lines = max(2, min(CAPTION_LINES, int(room // (7 * 1.25))))
        text_top = text_bottom + fixed + caption_lines * 7 * 1.25
        plot_bottom = text_top + GAP + bottom_decor
        plot_h = H - plot_top - plot_bottom
        hspace = PANEL_GAP / max((plot_h - 5 * PANEL_GAP) / 6, 1)  # gridspec's hspace is relative to a panel's height
        self.gs.update(left=fx(left), right=fx(right), top=1 - fy(plot_top), bottom=fy(plot_bottom), hspace=hspace)
        for ax, ss in zip(self.axes, self.gs):
            ax.set_position(ss.get_position(fig))
        self._text_box = (left, right, text_bottom, text_top)  # points: x0, x1, y0, y1 of the text block

        # right column
        self.relabel_hdr.set_position((fx(radio_x + 2), 1 - fy(plot_top) + fy(3)))
        self.kind_radio.ax.set_position([fx(radio_x), fy(plot_bottom), fx(RADIO_W), fy(H - plot_top - plot_bottom)])
        self.kind_key.set_position((fx(radio_x + 2), fy(plot_bottom - 4)))
        self.verdict_txt.set_position((fx(radio_x + 2), fy(plot_bottom - 4 - 2 * 8 * 1.25 - GAP)))

        # note / go-to row and buttons
        goto_w = 70
        self.goto_box.ax.set_position([fx(right - goto_w), fy(box_y), fx(goto_w), fy(BOX_H)])
        self.note_box.ax.set_position([fx(left), fy(box_y), fx(right - goto_w - 45 - left), fy(BOX_H)])
        n = len(self.buttons)
        w = (W - PAD - left - (n - 1) * GAP) / n
        for k, b in enumerate(self.buttons):
            b.ax.set_position([fx(left + k * (w + GAP)), fy(PAD), fx(w), fy(BUTTON_H)])

        self._place_texts()
        self._declutter_top()
        fig.canvas.draw_idle()

    def _measure_decor(self) -> None:
        """Measure the room the panels' tick labels and axis labels take (left of and under the plot) and lay the
        window out again if it changed."""
        r = self._renderer()
        lft = max(ax.bbox.x0 - ax.yaxis.get_tightbbox(r).x0 for ax in self.axes)
        bot = self.axes[-1].bbox.y0 - self.axes[-1].xaxis.get_tightbbox(r).y0
        decor = (self._pt(lft) + 3, self._pt(bot) + 3)
        if self._decor is None or max(abs(a - b) for a, b in zip(decor, self._decor)) > 1:
            self._decor = decor
            self._layout()

    def _place_texts(self) -> None:
        """Wrap the status, the red message and the caption to the plot's width and stack them in the text block,
        each directly under the one before; the caption gets what room is left (its last lines are cut)."""
        if not hasattr(self, "_text_box"):
            return
        W, H = self.fig.get_size_inches() * 72
        x0, x1, y0, y1 = self._text_box
        y = y1
        for artist, key, fs, most in ((self.status, "status", 9, STATUS_LINES),
                                      (self.message, "message", 8.5, MESSAGE_LINES),
                                      (self.logtxt, "log", 7, None)):
            line_h = fs * 1.25
            chars = max(20, int((x1 - x0) / (0.6 * fs)))  # monospace: every glyph is 0.6 em wide
            lines = []
            for raw in self._raw[key]:
                lines += [raw] if len(raw) <= chars else textwrap.wrap(raw, chars, subsequent_indent="    ")
            n = most if most is not None else int((y - y0) // line_h)
            if len(lines) > n:
                lines = lines[:n]
                if lines:
                    lines[-1] = lines[-1][:chars - 4].rstrip() + " ..."
            artist.set_text("\n".join(lines))
            artist.set_position((x0 / W, y / H))
            if lines:
                y -= len(lines) * line_h + 3

    def _declutter_top(self) -> None:
        """Keep the tags in the label strip (axes[0]) apart. Each tag, in turn, stays where it was drawn if it
        overlaps none already placed; otherwise it moves up or down within the strip, or is hidden if there is no
        room. The proposed new start / end tags go first, then the event's own id, then the rest as drawn."""
        ax, r = self.axes[0], self._renderer()
        texts = [t for t in ax.texts if t.get_text().strip()]
        for t in texts:
            if not hasattr(t, "_home"):
                t._home = t.get_position()
            t.set_position(t._home)
            t.set_visible(True)
        first = [t for t in texts if t in self._marks]
        own = [t for t in texts if t not in first and t.get_text().strip() == self.eid]
        order = first + own + [t for t in texts if t not in first and t not in own]
        box, placed = ax.bbox, []
        inv = ax.transData.inverted()
        for t in order:
            if _clipped_bbox(t, r) is None:
                continue  # outside the view
            x, y = t._home
            y_px = ax.transData.transform((0, y))[1]
            h = t.get_window_extent(r).height + 1
            for k in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5):
                t.set_position((x, inv.transform((0, y_px + k * h))[1]))
                bb = t.get_window_extent(r)
                if bb.y0 >= box.y0 - 0.5 and bb.y1 <= box.y1 + 0.5:
                    cb = _clipped_bbox(t, r)
                    if cb is not None and not any(cb.overlaps(o) for o in placed):
                        placed.append(cb)
                        break
            else:
                t.set_position((x, y))
                t.set_visible(False)

    def show_definitions(self):
        """Open (or bring back) a window with the event-id letters and every label kind's definition."""
        import warnings

        import matplotlib.pyplot as plt

        from .plots import kind_glossary
        if self._defs_fig is not None and plt.fignum_exists(self._defs_fig.number):
            fig = self._defs_fig
        else:
            text = kind_glossary(width=100)
            lines, fs, margin = text.count("\n") + 1, 9, 18
            fig = plt.figure("Label definitions", figsize=((100 * 0.6 * fs + 2 * margin) / 72,
                                                           (lines * fs * 1.25 + 2 * margin) / 72))
            t = fig.text(0, 1, text, fontsize=fs, family="monospace", va="top", color="#191919")

            def fit(_=None):  # keep the text inside the window when it is resized (or opened smaller than asked)
                W, H = fig.get_size_inches() * 72
                size = min(9, (W - 2 * margin) / (100 * 0.6), (H - 2 * margin) / (lines * 1.25))
                t.set_fontsize(max(size, 4))
                t.set_position((margin / W, 1 - margin / H))
                fig.canvas.draw_idle()
            fig.canvas.mpl_connect("resize_event", fit)
            fit()
            self._defs_fig = fig
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a headless backend cannot show a window
            fig.show()
        return fig

    # ----------------------------------------------------------------- actions

    def show(self, i: int) -> None:
        import matplotlib.dates as mdates
        from matplotlib.ticker import MaxNLocator

        from .plots import TZ, _caption, draw_axes, id_meaning

        self.i = max(0, min(i, len(self.queue) - 1))
        e, r = self.event, self.row()
        self._raw["message"] = []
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
        self.axes[0].callbacks.connect("xlim_changed", lambda _: self._declutter_top())  # zoom / pan
        for t in self.axes[3].texts:  # the threshold tag at the plot's right edge would run into the relabel list
            if t.get_text().startswith(" Heat-Ex Top wet"):
                t.set_text(" HX-Top wet")
        for ax in self.axes[1:]:  # the panels are short in this window: level axis labels and at most ~4 ticks
            ax.yaxis.label.set(size=8, rotation=0, ha="right", va="center")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))

        def coord(x, y):
            return f"{mdates.num2date(x, tz=TZ):%Y-%m-%d %H:%M} CT   y={y:.4g}"
        for ax in self.axes:
            ax.format_coord = coord
            if ax is not self.axes[-1]:
                ax.tick_params(labelbottom=False)
        flag = "   ⚑ needs confirmation" if e.needs_confirmation else ""
        self.title.set_text(f"[{self.i + 1}/{len(self.queue)}]  {e.id} = {id_meaning(e.id)}   ·   {e.load}   ·   "
                            f"{e.kind}{flag}")
        # text under the plot is kept narrower than the plot (and short enough to clear the note box):
        # why the event is flagged (the RAG question and answer) first, then the logbook lines
        x0, x1 = self._text_box[:2]
        width = max(40, int((x1 - x0) / (0.6 * 7)))  # the caption's font is 7 pt monospace
        why = flag_lines(flag_reasons(self.lab, e.id, self.rag_answers), width=width) if e.needs_confirmation else []
        cap = _caption(self.lab, self.t0, self.t1, {e.id}, width=width, limit=5)
        self._raw["log"] = (why + cap)[:CAPTION_LINES]
        self.new_kind = r.get("new_kind", "")
        if self.new_kind and self.new_kind not in self.kinds:
            bad.append(f"new_kind in review.csv: {self.new_kind!r} is not a kind (ignored)")
            self.new_kind = ""
        self._loading = True
        self.note_box.set_val(r.get("note", ""))
        self.kind_radio.set_active(self.kinds.index(self.new_kind or e.kind))
        self._loading = False
        self._measure_decor()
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
        self._raw["status"] = self._status_lines(e)
        self._place_texts()
        self._declutter_top()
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
        elif k == "d":
            self.show_definitions()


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

    print(f"{len(queue)} events to review; saving to {pdir / 'review.csv'}", flush=True)
    with review_keymaps():  # q, l, k off while the window is open; the global keymaps come back afterwards
        app = ReviewApp(lab, ev, pdir, queue, pad_min=args.pad, start_at=start,
                        rag_answers=load_rag_answers(out))  # keep: mpl holds callbacks weakly
        app.show_definitions()  # pops up next to the review window; d or the button brings it back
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
