"""Label fills, boil-off cooling and episodes in the target loads.

    python -m fridge_twin.labels                      # L06-L08 -> outputs/labels/
    python -m fridge_twin.labels --loads L07 --out /tmp/l07
    python -m fridge_twin.labels --ask-rag            # also put ambiguous cases to the ELOG RAG (cached)
    python -m fridge_twin.labels --plots              # also write review plots to outputs/labels/plots/
    python -m fridge_twin.labels --plots-only F047 N011   # just these events' close-ups
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .. import sources as S
from .pipeline import DEFAULT_LOADS, build
from .rag import RagCache, ask
from .report import write_report, write_tables

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.labels", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="Data_Analaysis folder (default: ../Data_Analaysis or $FRIDGE_TWIN_DATA)")
    ap.add_argument("--loads", nargs="+", default=list(DEFAULT_LOADS))
    ap.add_argument("--out", default=str(REPO / "outputs" / "labels"))
    ap.add_argument("--refresh-logbook", action="store_true", help="re-export the logbooks (ignore the cache)")
    ap.add_argument("--ask-rag", action="store_true",
                    help="ask the ELOG RAG about each ambiguous case not yet in rag_answers.json")
    ap.add_argument("--rag-effort", default="medium")
    ap.add_argument("--rag-log", action="store_true", help="let the RAG log its Q&A in Data_Analaysis")
    ap.add_argument("--rag-limit", type=int, default=0, help="ask at most this many new questions (0 = all)")
    ap.add_argument("--plots", action="store_true",
                    help="write review plots (one per day and per event) with index.md and review.csv")
    ap.add_argument("--plots-only", nargs="+", metavar="ID", help="plot only these event ids (no day plots)")
    args = ap.parse_args(argv)

    root = S.data_root(args.data_root)
    out = Path(args.out)
    cache_dir = out / ".cache"
    if args.refresh_logbook:
        (cache_dir / "logbook_entries.json").unlink(missing_ok=True)
    lab = build(root, loads=args.loads, cache_dir=cache_dir)

    rag = RagCache(out / "rag_answers.json")
    if args.ask_rag:
        todo = [r for r in lab.ambiguous.itertuples() if rag.get(r.case_id, r.question) is None]
        if args.rag_limit:
            todo = todo[:args.rag_limit]
        for i, r in enumerate(todo, 1):
            print(f"[rag {i}/{len(todo)}] {r.case_id}: {r.question[:90]}...", flush=True)
            try:
                answer = ask(root, r.question, effort=args.rag_effort, log=args.rag_log)
            except Exception as exc:  # keep going; the case stays "not yet consulted"
                print(f"  failed: {exc}", file=sys.stderr)
                continue
            rag.put(r.case_id, r.question, answer, f"{datetime.now():%Y-%m-%d %H:%M}")

    paths = write_tables(lab, out)
    report = write_report(lab, out, rag.data, root, argv)
    f = lab.fills
    print(f"{len(f)} fills ({(f['mode'] == 'hold').sum()} hold), {len(lab.boiloff)} boil-off intervals, "
          f"{len(lab.episodes)} episodes, {len(lab.ambiguous)} cases need confirmation")
    print(f"tables: {', '.join(p.name for p in paths.values())} in {out}")
    print(f"report: {report}")
    if args.plots or args.plots_only:
        from .plots import write_plots
        pdir = write_plots(lab, out, only=args.plots_only)
        print(f"plots: {pdir / 'index.md'} (verdicts go in {pdir / 'review.csv'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
