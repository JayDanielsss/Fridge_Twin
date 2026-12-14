"""Plot one labelled event (or any time window) to check and adjust its time range.

    python -m fridge_twin.labels.window F001                       # same close-up as plots/events/F001.png
    python -m fridge_twin.labels.window F001 --pad 30              # tighter view: 30 min either side
    python -m fridge_twin.labels.window F001 --from 19:00 --to 21:30
    python -m fridge_twin.labels.window F001 --start 20:05 --end 20:40     # draw a proposed range
    python -m fridge_twin.labels.window F001 --start -10m --end +1h        # ... relative to the label's own times
    python -m fridge_twin.labels.window F001 --show                # interactive window: zoom/pan, click to read times
    python -m fridge_twin.labels.window F001 --start 20:05 --end 20:40 --save --note "fill starts at RV open"
    python -m fridge_twin.labels.window F027 --kind "cold_fill (hold)" --save   # relabel the event
    python -m fridge_twin.labels.window --from "2024-06-06 18:00" --to "2024-06-07 02:00"   # any window

Times are US Central and can be written as
  "2024-06-06 20:05"   a full date and time,
  "20:05"              a time on the label's date (start/--from: the start's date; end/--to: the end's date),
  "-10m", "+1h", "+90m" an offset from the label's start (for --start/--from) or end (for --end/--to).

The proposed range is drawn as red lines over the current label. Plots go to
`<out>/plots/adjust/<id>.png`, so the review close-ups in `plots/events/` are left as they are.
`--save` writes the proposed range (and `--kind`, `--note`, `--verdict`) into the event's row of
`<out>/plots/review.csv`, the same file `python -m fridge_twin.labels.review` edits, so everything the review window
does can be done here too:

    python -m fridge_twin.labels.window F001 --verdict ok --save           # ok / wrong / unsure / exclude
    python -m fridge_twin.labels.window F001 --clear-verdict --save
    python -m fridge_twin.labels.window F001 --reset-times --save          # clear new_start / new_end
    python -m fridge_twin.labels.window F027 --clear-kind --save           # undo a relabel

For an event flagged "needs confirmation", the question put to the ELOG RAG and its cached answer
(`<out>/rag_answers.json`) are printed.

In `--show` mode, left-click anywhere (with zoom/pan off) to print the time under the cursor; every second
click prints a ready-to-run command with the two clicked times as --start and --end.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

import pandas as pd

from .. import sources as S
from .pipeline import DEFAULT_LOADS, build

REPO = Path(__file__).resolve().parents[2]
OFFSET_RE = re.compile(r"^([+-])\s*(\d+(?:\.\d+)?)\s*(m|min|h)$", re.I)
HHMM_RE = re.compile(r"^\d{1,2}:\d{2}$")
PROPOSED = "#d03b3b"
TIME_FLAGS = ("--start", "--end", "--from", "--to")


def parse_time(text: str, anchor: pd.Timestamp | None) -> pd.Timestamp:
    """Parse a Central time: full timestamp, 'HH:MM' on the anchor's date, or '+/-N m|h' from the anchor."""
    text = text.strip()
    m = OFFSET_RE.match(text)
    if m:
        if anchor is None:
            raise ValueError(f"'{text}' is an offset, which needs an event id to be relative to")
        sign, n, unit = m.groups()
        delta = pd.Timedelta(minutes=float(n) * (60 if unit.lower() == "h" else 1))
        return anchor + delta if sign == "+" else anchor - delta
    if HHMM_RE.match(text):
        if anchor is None:
            raise ValueError(f"'{text}' has no date; give 'YYYY-MM-DD HH:MM' when no event id is given")
        h, mi = map(int, text.split(":"))
        return anchor.normalize() + pd.Timedelta(hours=h, minutes=mi)
    return S.central(text)


def find_event(lab, event_id: str) -> pd.Series:
    from .plots import events
    ev = events(lab)
    hit = ev[ev.id.str.upper() == event_id.upper()]
    if hit.empty:
        sample = ", ".join(ev.id.head(8))
        raise SystemExit(f"no event '{event_id}' in these loads (ids look like: {sample}, ...)")
    return hit.iloc[0]


def _interactive_backend() -> str:
    return "macosx" if sys.platform == "darwin" else "TkAgg"


def draw_proposed(axes, new_start: pd.Timestamp | None, new_end: pd.Timestamp | None,
                  label: tuple[pd.Timestamp, pd.Timestamp] | None = None) -> list:
    """Draw a proposed range over the panels `axes` (axes[0] is the label strip): a red line and tag at each new
    edge, and a red hatch over the proposed range on the data panels. The range uses the label's own edge
    (`label` = (start, end)) where only one edge is new; without `label` it needs both edges. Returns the artists."""
    marks, top = [], axes[0]
    for t, word in ((new_start, "new start"), (new_end, "new end")):
        if t is None:
            continue
        marks += [ax.axvline(t, color=PROPOSED, lw=1.6, zorder=4) for ax in axes]
        marks.append(top.text(t, 3.45, f" {word} {t:%H:%M}", color=PROPOSED, fontsize=8, fontweight="bold",
                              va="top", clip_on=True))
    if new_start is None and new_end is None:
        return marks
    a = new_start if new_start is not None else (label[0] if label else None)
    b = new_end if new_end is not None else (label[1] if label else None)
    if a is not None and b is not None and a < b:
        marks += [ax.axvspan(a, b, facecolor="none", edgecolor=PROPOSED, lw=0, hatch="\\\\", alpha=0.35,
                             zorder=0.7) for ax in axes[1:]]
    return marks


def load_rag_answers(out: Path) -> dict[str, dict]:
    """The cached ELOG RAG answers (`<out>/rag_answers.json`, keyed 'case_id::question'), or {} if none."""
    path = Path(out) / "rag_answers.json"
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def flag_reasons(lab, event_id: str, answers: dict[str, dict] | None = None) -> list[dict]:
    """Why an event is flagged "needs confirmation": the needs_confirmation cases (`lab.ambiguous`) about it (its
    own case, or a group case 'G-...' listing it), each with the RAG question and the cached answer (or None).
    The same rule as `plots._flagged_ids`."""
    amb = getattr(lab, "ambiguous", None)
    if amb is None or not len(amb):
        return []
    out = []
    for r in amb.itertuples():
        members = {s.strip() for s in r.subject.split(",")} if r.case_id.startswith("G-") else set()
        if r.case_id == event_id or event_id in members:
            ans = (answers or {}).get(f"{r.case_id}::{r.question}")
            out.append(dict(case_id=r.case_id, kind=r.kind, detail=r.detail, question=r.question,
                            answer=ans["answer"].strip() if ans else None,
                            asked_at=ans.get("asked_at", "") if ans else ""))
    return out


def flag_lines(reasons: list[dict], width: int = 135, max_cases: int = 2) -> list[str]:
    """A short version of `flag_reasons` for under a plot: two lines per case (the question, the RAG answer)."""
    lines = []
    for c in reasons[:max_cases]:
        lines.append(textwrap.shorten(f"⚑ {c['case_id']} ({c['kind']})  Q: {c['question']}", width, placeholder=" ..."))
        a = " ".join(c["answer"].split()) if c["answer"] else "not asked yet (python -m fridge_twin.labels --ask-rag)"
        lines.append(textwrap.shorten(f"    RAG: {a}", width, placeholder=" ..."))
    if len(reasons) > max_cases:
        lines.append(f"    ... {len(reasons) - max_cases} more case(s) in needs_confirmation.csv / report.md")
    return lines


def _print_flags(reasons: list[dict]) -> None:
    print(f"needs confirmation ({len(reasons)} case(s)):")
    for c in reasons:
        print(f"  {c['case_id']} ({c['kind']}): {c['detail']}")
        print(textwrap.fill(f"Q: {c['question']}", 110, initial_indent="    ", subsequent_indent="       "))
        if c["answer"]:
            a = textwrap.shorten(" ".join(c["answer"].split()), 1200, placeholder=" ... (full answer in report.md)")
            print(textwrap.fill(f"RAG ({c['asked_at']}): {a}", 110, initial_indent="    ", subsequent_indent="       "))
        else:
            print("    RAG: not asked yet (python -m fridge_twin.labels --ask-rag)")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    fixed, i = [], 0
    while i < len(argv):  # let "--start -10m" through: argparse would take "-10m" for a flag
        if argv[i] in TIME_FLAGS and i + 1 < len(argv) and OFFSET_RE.match(argv[i + 1]):
            fixed.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            fixed.append(argv[i])
            i += 1
    argv = fixed
    ap =argparse.ArgumentParser(prog="python -m fridge_twin.labels.window", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", nargs="?", help="event id from plots/index.md (F001, N011, B04, M012, ...)")
    ap.add_argument("--from", dest="t_from", help="left edge of the view (default: label start - pad)")
    ap.add_argument("--to", dest="t_to", help="right edge of the view (default: label end + pad)")
    ap.add_argument("--pad", type=float, default=90, help="minutes shown either side of the label (default 90)")
    ap.add_argument("--start", help="proposed new start, drawn in red")
    ap.add_argument("--end", help="proposed new end, drawn in red")
    ap.add_argument("--show", action="store_true", help="open an interactive window instead of only saving a PNG")
    ap.add_argument("--save", action="store_true",
                    help="write --start/--end, --kind, --note and the verdict flags into <out>/plots/review.csv")
    ap.add_argument("--note", default="", help="note stored with --save")
    ap.add_argument("--kind", help="relabel the event as this kind with --save (e.g. 'cold_fill (hold)', boiloff, stall)")
    ap.add_argument("--clear-kind", action="store_true", help="undo a relabel with --save (clears new_kind)")
    ap.add_argument("--verdict", choices=("ok", "wrong", "unsure", "exclude"),
                    help="set the verdict with --save (exclude: drop this event from the labels)")
    ap.add_argument("--clear-verdict", action="store_true", help="clear the verdict with --save")
    ap.add_argument("--reset-times", action="store_true",
                    help="clear new_start / new_end with --save (back to the label's own times)")
    ap.add_argument("--png", help="write the PNG here (default <out>/plots/adjust/<id>.png)")
    ap.add_argument("--data-root", help="Data_Analaysis folder (default: ../Data_Analaysis or $FRIDGE_TWIN_DATA)")
    ap.add_argument("--loads", nargs="+", default=list(DEFAULT_LOADS))
    ap.add_argument("--out", default=str(REPO / "outputs" / "labels"))
    args = ap.parse_args(argv)

    if not args.id and not (args.t_from and args.t_to):
        ap.error("give an event id, or both --from and --to")
    if args.save and not args.id:
        ap.error("--save needs an event id")
    edits = {"--kind": args.kind, "--clear-kind": args.clear_kind, "--verdict": args.verdict,
             "--clear-verdict": args.clear_verdict, "--reset-times": args.reset_times}
    if args.save and not (args.start or args.end or args.note or any(edits.values())):
        ap.error("--save needs --start, --end, --kind, --clear-kind, --note, --verdict, --clear-verdict or --reset-times")
    for flag, val in edits.items():
        if val and not args.save:
            ap.error(f"{flag} only takes effect with --save")
    for a, b in (("--kind", "--clear-kind"), ("--verdict", "--clear-verdict")):
        if edits[a] and edits[b]:
            ap.error(f"give {a} or {b}, not both")
    if args.reset_times and (args.start or args.end):
        ap.error("give --reset-times or --start/--end, not both")

    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    from .plots import TZ, _caption, plot_window
    if args.show:
        plt.switch_backend(_interactive_backend())

    out = Path(args.out)
    lab = build(S.data_root(args.data_root), loads=args.loads, cache_dir=out / ".cache")

    ev = find_event(lab, args.id) if args.id else None
    a_start = ev.start if ev is not None else None
    a_end = ev.end if ev is not None else None
    try:
        new_start = parse_time(args.start, a_start) if args.start else None
        new_end = parse_time(args.end, a_end) if args.end else None
        pad = pd.Timedelta(minutes=args.pad)
        t0 = parse_time(args.t_from, a_start) if args.t_from else a_start - pad
        t1 = parse_time(args.t_to, a_end) if args.t_to else a_end + pad
    except ValueError as exc:
        ap.error(str(exc))
    if new_start is not None and new_end is not None and new_end <= new_start:
        ap.error(f"--end {new_end:%m-%d %H:%M} is not after --start {new_start:%m-%d %H:%M}")
    margin = pd.Timedelta(minutes=20)  # keep a proposed edge visible even if the view was set too tight
    if new_start is not None and not args.t_from:
        t0 = min(t0, new_start - margin)
    if new_end is not None and not args.t_to:
        t1 = max(t1, new_end + margin)
    if t1 <= t0:
        ap.error("the view's right edge is not after its left edge")

    fmt = "%Y-%m-%d %H:%M"
    if ev is not None:
        title = f"{ev.id}  {ev.load}  label {ev.start:{fmt}} - {ev.end:%H:%M}   {ev.kind}"
        if new_start is not None or new_end is not None:
            ns = f"{new_start:%H:%M}" if new_start is not None else "(same)"
            ne = f"{new_end:%H:%M}" if new_end is not None else "(same)"
            title += f"   ->  proposed {ns} - {ne}"
        focus, ids = (ev.start, ev.end, ev.id), {ev.id}
    else:
        title, focus, ids = f"window {t0:{fmt}} - {t1:{fmt}}", None, set()
    caption = _caption(lab, t0, t1, ids)

    fig = plot_window(lab, t0, t1, title, None, focus=focus, caption=caption)
    axes = fig.axes[:6]
    draw_proposed(axes, new_start, new_end, (ev.start, ev.end) if ev is not None else None)

    name = ev.id if ev is not None else f"window_{t0:%Y%m%d_%H%M}"
    png = Path(args.png) if args.png else out / "plots" / "adjust" / f"{name}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=100)
    print(f"plot: {png}")
    if ev is not None:
        print(f"label: {ev.id} {ev.kind} {ev.start:{fmt}} -> {ev.end:{fmt}}  ({ev.summary})")
        reasons = flag_reasons(lab, ev.id, load_rag_answers(out))
        if reasons:
            _print_flags(reasons)
    if new_start is not None or new_end is not None:
        s = f"{new_start:{fmt}}" if new_start is not None else "(unchanged)"
        e = f"{new_end:{fmt}}" if new_end is not None else "(unchanged)"
        print(f"proposed: {s} -> {e}")
    if args.save:
        from .plots import relabel_kinds, set_review
        fields = {k: f"{t:{fmt}}" for k, t in (("new_start", new_start), ("new_end", new_end)) if t is not None}
        if args.reset_times:
            fields.update(new_start="", new_end="")
        if args.kind:
            kinds = relabel_kinds()
            if args.kind != ev.kind and args.kind not in kinds:
                raise SystemExit(f"not saved: unknown kind {args.kind!r}; one of: {', '.join(kinds)}")
            fields["new_kind"] = "" if args.kind == ev.kind else args.kind
        if args.clear_kind:
            fields["new_kind"] = ""
        if args.verdict or args.clear_verdict:
            fields["verdict"] = args.verdict or ""
        if args.note:
            fields["note"] = args.note
        try:
            set_review(out / "plots", ev.id, f"{ev.start:{fmt}}", **fields)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"not saved: {exc.args[0] if exc.args else exc}")
        print(f"saved: {out / 'plots' / 'review.csv'} ({ev.id}: {fields})")

    if args.show:
        clicks: list[pd.Timestamp] = []

        def on_click(event):
            tb = getattr(fig.canvas, "toolbar", None)
            if event.inaxes is None or event.button != 1 or (tb is not None and getattr(tb, "mode", "")):
                return
            t = pd.Timestamp(mdates.num2date(event.xdata, tz=TZ)).floor("min")
            clicks.append(t)
            for ax in axes:
                ax.axvline(t, color="#2b6cb0", lw=1, ls=(0, (2, 2)), zorder=5)
            fig.canvas.draw_idle()
            print(f"click {len(clicks)}: {t:{fmt}}", flush=True)
            if len(clicks) % 2 == 0:
                a, b = sorted(clicks[-2:])
                who = ev.id if ev is not None else ""
                print(f"  -> python -m fridge_twin.labels.window {who} --start \"{a:{fmt}}\" --end \"{b:{fmt}}\"",
                      flush=True)

        fig.canvas.mpl_connect("button_press_event", on_click)
        print("window open: zoom/pan with the toolbar; with both off, left-click to read times. Close it to exit.")
        plt.show()
    else:
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
