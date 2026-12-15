"""The black-box fill twin (#7): train, evaluate and replay. L06 + L07 only; L08 is never read.

    python -m fridge_twin.blackbox train --family all --final            # 5 fold models + a final model per family
    python -m fridge_twin.blackbox train --family gru --folds 0,1 --config my.json --device mps
    python -m fridge_twin.blackbox eval --family all                     # rollouts, metrics.csv, report.md, plots
    python -m fridge_twin.blackbox replay --family gru --episode E011    # one held-out whole-episode rollout

Outputs in --out (default outputs/blackbox): folds.csv; <family>/fold_<k>/{model.pt, config.json, train_log.csv};
<family>/final/; rollouts/<family>/<episode>.parquet; horizon_<family>.parquet; metrics.csv; lhe_fill.csv;
horizons.csv; report.md; plots/. Needs the optional extra: pip install -e '.[blackbox]'.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import FAMILIES, TwinConfig, config_from_dict

REPO = Path(__file__).resolve().parents[2]


def _families(arg: str) -> list[str]:
    return list(FAMILIES) if arg == "all" else [arg]


def _env_cfg(path: str):
    from ..env.config import EnvConfig
    return EnvConfig.from_constants(Path(path)) if Path(path).exists() else EnvConfig()


def _configs(args) -> list[TwinConfig]:
    base = json.loads(Path(args.config).read_text()) if args.config else {}
    out = []
    for f in _families(args.family):
        d = {**base, "family": f}
        if args.device:
            d["device"] = args.device
        out.append(config_from_dict(d))
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.blackbox", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--family", choices=[*FAMILIES, "all"], default="all" if name != "replay" else "gru")
        p.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
        p.add_argument("--out", default=str(REPO / "outputs" / "blackbox"))
        p.add_argument("--constants", default=str(REPO / "outputs" / "actuators" / "constants.csv"))
        if name == "train":
            p.add_argument("--folds", default="all", help="'all' or a comma list, e.g. 0,1")
            p.add_argument("--final", action="store_true", help="also train the final model on every episode")
            p.add_argument("--config", help="JSON file of TwinConfig settings")
            p.add_argument("--device", choices=["cpu", "mps", "cuda"])
        if name == "replay":
            p.add_argument("--episode", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)

    if args.cmd == "train":
        from .train import train_family
        cfgs = _configs(args)                      # a bad config fails before any data is read
        folds = None if args.folds == "all" else [int(k) for k in args.folds.split(",")]
        for cfg in cfgs:
            train_family(Path(args.dataset), out, cfg, folds, args.final, _env_cfg(args.constants), verbose=True)
        return 0

    if args.cmd == "eval":
        from .evaluate import evaluate_family
        from .report import write_report
        for f in _families(args.family):
            evaluate_family(Path(args.dataset), out, f, _env_cfg(args.constants), verbose=True)
        print(f"wrote {write_report(out)}")
        return 0

    # replay
    import torch

    from .backend import BlackBoxBackend
    from .data import load_train
    from .evaluate import rollout_trace
    eps = load_train(Path(args.dataset))
    if args.episode not in eps:
        ap.error(f"no episode {args.episode} in the train split")
    path = None
    for p in sorted((out / args.family).glob("fold_*/model.pt")):
        if args.episode in torch.load(p, map_location="cpu", weights_only=False)["meta"]["held_out"]:
            path = p
    if path is None:
        ap.error(f"no fold model of {args.family} holds out {args.episode}: run train first")
    tr = rollout_trace(eps[args.episode], BlackBoxBackend(path), _env_cfg(args.constants))
    d = out / "rollouts" / args.family
    d.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(d / f"{args.episode}.parquet")
    for c in ("obs__nose_lhe_pct", "obs__fridge_1000_torr"):
        rec = tr[f"rec__{c}"].to_numpy(float)
        print(f"{c}: twin MAE {np.nanmean(np.abs(tr[c].to_numpy(float) - rec)):.4g}, "
              f"persistence {np.nanmean(np.abs(rec[0] - rec)):.4g}")
    print(f"wrote {d / args.episode}.parquet ({path.parent.name} model)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
