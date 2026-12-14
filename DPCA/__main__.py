"""Dynamic PCA detector and twin basis (#34).

    python -m DPCA fit                    # outputs/dataset + outputs/labels -> outputs/dpca/{detector,twin_basis}/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from DPCA import io
from DPCA.core import fit_matrix, fit_model
from DPCA.data import channels, fit_mask, load_split, overfill_fill_ids, segment_id
from DPCA.limits import lolo_limits
from DPCA.score import choose_twin_k
from DPCA.select import choose_lag, parallel_analysis, validation_spe

REPO = Path(__file__).resolve().parents[1]


def _commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
        return r.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _meta(fit: str, argv: list[str], args: argparse.Namespace, df: pd.DataFrame, cols: list[str],
          L: int, mask: pd.Series, segments: pd.Series, params: dict) -> dict:
    n_rows = len(fit_matrix(df, cols, L, segments, mask)[1])
    return {"fit": fit, "argv": argv, "dataset": str(args.dataset), "labels": str(args.labels),
            "selection": str(args.selection), "git_commit": _commit(), "parameters": params,
            "n_fit_rows": n_rows, "fit_loads": sorted(df.loc[mask, "ctx__load"].dropna().unique().tolist())}


def fit(args: argparse.Namespace, argv: list[str]) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_split(Path(args.dataset), "train")  # L06 + L07 only; test.parquet is never read here
    seg = segment_id(df)
    over = overfill_fill_ids(Path(args.labels))
    params = {"l_max": args.l_max, "eps": args.eps, "q": args.q}

    cols = channels(Path(args.selection), "detector")
    mask = fit_mask(df, "detector", over)
    lag = choose_lag(df, cols, seg, mask, args.l_max, args.eps)
    L = lag.L
    lag.table.to_csv(out / "lag_selection.csv", index=False)
    validation_spe(df, cols, seg, mask, l_max=args.l_max).to_csv(out / "validation_spe.csv", index=False)
    k = max(1, parallel_analysis(fit_matrix(df, cols, L, seg, mask)[1].to_numpy()))
    model = fit_model(df, cols, L, k, seg, mask)
    lim = lolo_limits(df, cols, L, k, seg, mask, q=args.q)
    io.save(model, lim, out / "detector",
            _meta("detector", argv, args, df, cols, L, mask, seg, {**params, "k_rule": "parallel_analysis"}))

    tcols = channels(Path(args.selection), "twin_basis")
    tmask = fit_mask(df, "twin_basis", over)
    tk, met, sweep = choose_twin_k(df, tcols, L, seg, tmask, k_max=args.k_max, rmse_z_max=args.rmse_z_max,
                                  crossing_max_min=args.crossing_max_min)
    sweep.to_csv(out / "twin_k_sweep.csv", index=False)
    twin = fit_model(df, tcols, L, tk, seg, tmask)
    tparams = {**params, "k_max": args.k_max, "rmse_z_max": args.rmse_z_max,
               "crossing_max_min": args.crossing_max_min}
    io.save(twin, None, out / "twin_basis",
            {**_meta("twin_basis", argv, args, df, tcols, L, tmask, seg, tparams), "criterion_met": bool(met)})

    print(f"L={L}, detector k={k}, twin k={tk} ({'criterion met' if met else 'criterion NOT met'})")
    print(f"out: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m DPCA", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="fit the detector and the twin basis on L06+L07")
    f.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"), help="folder with train.parquet (#2)")
    f.add_argument("--labels", default=str(REPO / "outputs" / "labels"), help="folder with fills.csv")
    f.add_argument("--selection", default=str(REPO / "outputs" / "obs_select" / "selection.csv"))
    f.add_argument("--out", default=str(REPO / "outputs" / "dpca"))
    f.add_argument("--l-max", type=int, default=10, help="largest lag searched (default 10)")
    f.add_argument("--eps", type=float, default=0.01, help="lag-selection eigenvalue cut (default 0.01)")
    f.add_argument("--q", type=float, default=0.99, help="limit quantile (default 0.99)")
    f.add_argument("--k-max", type=int, default=40, help="largest twin k swept (default 40)")
    f.add_argument("--rmse-z-max", type=float, default=0.1, help="twin criterion: key-channel RMSE in z units (default 0.1)")
    f.add_argument("--crossing-max-min", type=float, default=1.0,
                   help="twin criterion: median crossing error in minutes (default 1)")
    f.set_defaults(run=fit)
    args = ap.parse_args(argv)
    return args.run(args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
