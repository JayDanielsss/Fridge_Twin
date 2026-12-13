"""Choose the agent's observation channels from the #2 train split (correlation clusters + PCA, never as features).

    python -m fridge_twin.obs_select                          # outputs/dataset -> outputs/obs_select/
    python -m fridge_twin.obs_select --corr-threshold 0.9     # coarser clusters
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import abs_corr, cluster, pca
from .data import build_fit_data, load_train
from .report import write_outputs
from .select import PRIORITY_CSV, load_priority, redundancy_checks, select

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.obs_select", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"), help="folder with train.parquet (#2)")
    ap.add_argument("--out", default=str(REPO / "outputs" / "obs_select"))
    ap.add_argument("--corr-threshold", type=float, default=0.95, help="cluster cut on max(|Pearson|, |Spearman|) (default 0.95)")
    ap.add_argument("--priority", default=str(PRIORITY_CSV), help="channel rank / exclude list")
    args = ap.parse_args(argv)
    if not 0 < args.corr_threshold < 1:
        ap.error("--corr-threshold must be between 0 and 1")

    fit = build_fit_data(load_train(Path(args.dataset)))
    corr = abs_corr(fit.X)
    ids, Z = cluster(corr, args.corr_threshold)
    res = pca(fit.X)
    table = select(fit, corr, ids, res, load_priority(Path(args.priority)))
    paths = write_outputs(Path(args.out), fit, corr, Z, ids, res, table, redundancy_checks(corr),
                          args.corr_threshold, argv)
    print(f"{res.n95} components for 95 % variance; kept {int(table.kept.sum())} of {len(table)} channels")
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
