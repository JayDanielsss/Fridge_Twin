"""Build the 1-minute episode dataset (train L06+L07, test L08).

    python -m fridge_twin.dataset                     # L06-L08 -> outputs/dataset/
    python -m fridge_twin.dataset --loads L07 --out /tmp/l07    # quick partial build
    python -m fridge_twin.dataset --ask-rag           # also ask the ELOG RAG the set-point / nose-probe
                                                      # questions in rag_questions.csv (cached)
    python -m fridge_twin.dataset --no-review         # the detector's raw labels, ignoring the label review
    python -m fridge_twin.dataset --review my.csv     # apply this review file instead

By default the #1 label review, outputs/labels/plots/review.csv, is applied after detection, exactly as
`python -m fridge_twin.labels` does, so the dataset's fills and episodes match outputs/labels/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from datetime import datetime

from .. import sources as S
from ..labels.apply_review import load_review
from ..labels.rag import RagCache, ask
from .build import build_dataset, rag_questions

REPO = Path(__file__).resolve().parents[2]


DEFAULT_REVIEW = REPO / "outputs" / "labels" / "plots" / "review.csv"


def resolve_review(ap: argparse.ArgumentParser, args) -> tuple[pd.DataFrame | None, Path | None]:
    """The review to apply, as `python -m fridge_twin.labels` resolves it: none with --no-review, the --review file
    (an error if missing), else the default review.csv if it exists."""
    if args.no_review:
        return None, None
    path = Path(args.review) if args.review else DEFAULT_REVIEW
    if path.exists():
        return load_review(path), path
    if args.review:
        ap.error(f"--review {path}: no such file")
    return None, None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="Data_Analaysis folder (default: ../Data_Analaysis or $FRIDGE_TWIN_DATA)")
    ap.add_argument("--loads", nargs="+", default=["L06", "L07", "L08"])
    ap.add_argument("--out", default=str(REPO / "outputs" / "dataset"))
    ap.add_argument("--labels-cache", default=str(REPO / "outputs" / "labels" / ".cache"),
                    help="logbook export cache shared with python -m fridge_twin.labels")
    ap.add_argument("--ask-rag", action="store_true",
                    help="ask the ELOG RAG each question in rag_questions.csv not yet in <out>/rag_answers.json")
    ap.add_argument("--rag-effort", default="medium")
    ap.add_argument("--rag-log", action="store_true", help="let the RAG log its Q&A in Data_Analaysis")
    rv = ap.add_mutually_exclusive_group()
    rv.add_argument("--no-review", action="store_true", help="do not apply the label review: the detector's raw labels")
    rv.add_argument("--review", metavar="PATH",
                    help="label review file to apply (default: outputs/labels/plots/review.csv if it exists)")
    args = ap.parse_args(argv)
    review, review_path = resolve_review(ap, args)

    root = S.data_root(args.data_root)
    if args.ask_rag:
        rag = RagCache(Path(args.out) / "rag_answers.json")
        todo = [r for r in rag_questions().itertuples() if rag.get(r.case_id, r.question) is None]
        for i, r in enumerate(todo, 1):
            print(f"[rag {i}/{len(todo)}] {r.case_id}: {r.question[:90]}...", flush=True)
            try:
                answer = ask(root, r.question, effort=args.rag_effort, log=args.rag_log)
            except Exception as exc:  # keep going; the question stays "not yet consulted"
                print(f"  failed: {exc}", file=sys.stderr)
                continue
            rag.put(r.case_id, r.question, answer, f"{datetime.now():%Y-%m-%d %H:%M}")
    print(f"label review: {review_path}" if review is not None else "label review: none (raw detector labels)")
    paths = build_dataset(root, args.loads, Path(args.out), cache_dir=Path(args.labels_cache), argv=argv,
                          review=review, review_path=review_path)
    for split in ("train", "test"):
        if split in paths:
            df = pd.read_parquet(paths[split], columns=["ctx__load"])
            print(f"{split}: {len(df)} minutes ({', '.join(sorted(df.ctx__load.unique()))}) -> {paths[split]}")
    for k, p in paths.items():
        if k not in ("train", "test"):
            print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
