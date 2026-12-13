"""Build the 1-minute episode dataset (train L06+L07, test L08).

    python -m fridge_twin.dataset                     # L06-L08 -> outputs/dataset/
    python -m fridge_twin.dataset --loads L07 --out /tmp/l07    # quick partial build
    python -m fridge_twin.dataset --ask-rag           # also ask the ELOG RAG the set-point / nose-probe
                                                      # questions in rag_questions.csv (cached)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from datetime import datetime

from .. import sources as S
from ..labels.rag import RagCache, ask
from .build import build_dataset, rag_questions

REPO = Path(__file__).resolve().parents[2]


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
    args = ap.parse_args(argv)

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
    paths = build_dataset(root, args.loads, Path(args.out), cache_dir=Path(args.labels_cache), argv=argv)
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
