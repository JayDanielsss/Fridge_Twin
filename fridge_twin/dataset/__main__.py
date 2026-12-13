"""Build the 1-minute episode dataset (train L06+L07, test L08).

    python -m fridge_twin.dataset                     # L06-L08 -> outputs/dataset/
    python -m fridge_twin.dataset --loads L07 --out /tmp/l07    # quick partial build
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import sources as S
from .build import build_dataset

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
    args = ap.parse_args(argv)

    root = S.data_root(args.data_root)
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
