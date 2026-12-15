"""The grey-box fill twin's command line (#6). Subcommands grow with the sub-issues (fit #41, report #43).

    python -m fridge_twin.greybox replay --episodes E002 E003      # training episodes (L06 + L07) only
    python -m fridge_twin.greybox replay                           # every training episode
    python -m fridge_twin.greybox replay --episodes E002 --plot    # plus <out>/replay/<episode>_resistors.png
    python -m fridge_twin.greybox resistors                        # fit the resistor curves (#38)
    python -m fridge_twin.greybox fit                              # stage-1 physics fit on L06 + L07 (#41)
    python -m fridge_twin.greybox fit --max-windows 40 --max-nfev 3 --out /tmp/x    # a quick smoke run

`replay` drives the twin inside `FillEnv` with the operator's recorded actions (`ReplayPolicy`) and writes
<out>/replay/<episode>.parquet: one row per minute (row 0 = reset) with `rec__<channel>` (recording),
`twin__<channel>` (twin), the twin's internal states as `x__<name>`, and `lhe_drawn_l` / `operator_draw_l`; plus
<out>/replay/summary.csv: per episode and channel, the twin's mean absolute error beside the persistence baseline
(the first minute held). Every recorded minute is replayed, even past a fail state the environment would end on.
`resistors` fits the level-resistor thermometer curves, their dry nodes and the baffle node (fit_resistors.py) and
writes <out>/resistor_curves.csv, which the twin loads when present.
`fit` rolls the twin over 2-hour windows of the training episodes and fits the physics parameters (fit.py): it writes
<out>/params.json (with the data hash and date, which the backend loads when present), fit_log.csv (per-window loss
terms before and after), fit_parameters.csv and fit_meta.json.
Only `train.parquet` is read: the test load (L08) is reserved for #8.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..env.config import EnvConfig
from ..env.core import FillEnv
from ..env.episodes import OBS_CHANNELS, DatasetEpisodes, Episode
from ..env.replay import ReplayPolicy
from .backend import PHYSICS_CHANNELS, GreyBoxBackend
from .params import DEFAULT_PATH, load_params
from .resistors import DEFAULT_PATH as RESISTORS_PATH
from .resistors import load_model, save_model

REPO = Path(__file__).resolve().parents[2]


def replay_episode(episode: Episode, backend: GreyBoxBackend, cfg: EnvConfig) -> pd.DataFrame:
    """Run the operator's actions through the twin; one row per minute, recording beside twin. Every recorded minute
    is replayed: a fail state that would end an RL episode is written to `fail_states` / `terminated`, not obeyed
    (the twin is judged on the whole episode, and the resistors are still the recording's in #37)."""
    env = FillEnv(backend, config=cfg)
    env.reset(options={"episode": episode})
    pol = ReplayPolicy(episode)
    rec = episode.frame
    rows = [_row(env, rec, 0, {}, 0.0, "", False)]
    while env.t < len(episode) - 1:
        _, _, term, _, info = env.step(pol(env.t + 1))
        rows.append(_row(env, rec, env.t, info["extras"], info["lhe_drawn"],
                         ";".join(info["fault_labels"]["fail_states"]), term))
    return pd.DataFrame(rows).set_index("time")


def _row(env: FillEnv, rec: pd.DataFrame, t: int, extras: dict, lhe: float, fails: str, term: bool) -> dict:
    r = {"time": rec.index[t], "t": t, "fail_states": fails, "terminated": bool(term)}
    r.update({f"rec__{c}": float(rec[c].iat[t]) for c in OBS_CHANNELS})
    r.update({f"twin__{c}": float(env.obs[c]) for c in OBS_CHANNELS})
    r.update({f"x__{k}": float(v) for k, v in extras.items()})
    r["lhe_drawn_l"] = float(lhe)
    r["operator_draw_l"] = float(env.op_draw[t])
    return r


def summarise(trace: pd.DataFrame, episode_id: str) -> pd.DataFrame:
    """Twin and persistence MAE per physics channel over the episode (rows after reset, recorded minutes only)."""
    out = []
    for c in PHYSICS_CHANNELS:
        rec, twin = trace[f"rec__{c}"].iloc[1:], trace[f"twin__{c}"].iloc[1:]
        ok = rec.notna()
        if not ok.any():
            continue
        first = trace[f"rec__{c}"].iat[0]
        out.append({"episode": episode_id, "channel": c, "minutes": int(ok.sum()),
                    "twin_mae": float((twin[ok] - rec[ok]).abs().mean()),
                    "persistence_mae": float((first - rec[ok]).abs().mean()) if np.isfinite(first) else np.nan,
                    "rec_mean": float(rec[ok].mean()), "twin_mean": float(twin[ok].mean())})
    out.append({"episode": episode_id, "channel": "lhe_drawn_total_l", "minutes": len(trace) - 1,
                "twin_mae": np.nan, "persistence_mae": np.nan, "rec_mean": float(trace["operator_draw_l"].sum()),
                "twin_mean": float(trace["lhe_drawn_l"].sum())})
    return pd.DataFrame(out)


def cmd_replay(args, ap) -> int:
    eps = DatasetEpisodes(Path(args.dataset), splits=("train",))
    ids = args.episodes or eps.ids("train")
    unknown = [e for e in ids if e not in set(eps.ids("train"))]
    if unknown:
        ap.error(f"not training episodes: {' '.join(unknown)} (only L06 + L07 are replayed here)")
    params = load_params(Path(args.params))
    constants = Path(args.constants)
    cfg = EnvConfig.from_constants(constants) if constants.exists() else EnvConfig()
    out = Path(args.out) / "replay"
    out.mkdir(parents=True, exist_ok=True)
    resistors = load_model(Path(args.resistors))
    summaries = []
    for eid in ids:
        trace = replay_episode(eps.get(eid), GreyBoxBackend(params=params, resistors=resistors), cfg)
        trace.to_parquet(out / f"{eid}.parquet")
        if args.plot:
            from .plots import plot_resistors
            plot_resistors(trace, eid, resistors, out / f"{eid}_resistors.png")
        summaries.append(summarise(trace, eid))
        s = summaries[-1].set_index("channel")
        print(f"{eid}: {len(trace) - 1} steps; nose MAE twin {s.at['obs__nose_lhe_pct', 'twin_mae']:.1f} % "
              f"vs persistence {s.at['obs__nose_lhe_pct', 'persistence_mae']:.1f} %")
    pd.concat(summaries).to_csv(out / "summary.csv", index=False)
    print(f"wrote {len(ids)} replays and summary.csv to {out}")
    return 0


def cmd_resistors(args) -> int:
    from .fit_resistors import fit, load_train
    model, stats = fit(load_train(Path(args.dataset)))
    path = Path(args.out) / "resistor_curves.csv"
    save_model(model, path, stats)
    for row in stats:
        c = model.curves[row["sensor"]]
        tau = model.separator.tau_s if row["sensor"].startswith("separator") else c.tau_s
        print(f"{row['sensor']:17s} b {c.b:.4f}  wet n {row['wet_minutes']:5d} rms {row.get('wet_rms_ohm', np.nan):5.1f}"
              f"  dry rms {row.get('dry_rms_ohm', np.nan):5.1f} Ohm  tau {tau:6.0f} s")
    b, s = model.baffle, model.separator
    print(f"baffle node: G {b.g_w_per_k:.3g} W/K, exhaust weight {b.w_exhaust:.2f}, C {b.c_j_per_k:.3g} J/K")
    print(f"separator node (Top and Bottom): G {s.g_w_per_k:.3g} W/K, separator-gas weight {s.w_sep:.3f}, "
          f"exhaust weight {s.w_exhaust:.2f}, lag {s.tau_s:.0f} s")
    print(f"wrote {path}")
    return 0


def cmd_fit(args) -> int:
    from . import fit
    r = fit.run_fit(Path(args.dataset), Path(args.out), Path(args.constants),
                    Path(args.resistors) if Path(args.resistors).exists() else None, seed=args.seed,
                    max_windows=args.max_windows, max_nfev=args.max_nfev, workers=args.workers,
                    n_steps=args.window_steps, stride=args.stride, init=Path(args.init) if args.init else None, verbose=0 if args.quiet else 1)
    m = r["meta"]
    print(r["table"].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for k in fit.TERMS:
        print(f"{k:9s} chi2 prior {m['loss_prior'][k]:12.1f}  fit {m['loss_fit'][k]:12.1f}")
    print(f"{m['windows']} windows, {m['nfev']} evaluations, {m['wall_time_s']:.0f} s, status {m['status']}: "
          f"{m['message']}")
    print(f"at a bound: {m['at_bound'] or 'none'}; wrote {Path(args.out) / 'params.json'}")
    return 0


def cmd_checks(args) -> int:
    from . import fit_checks as fc
    params = load_params(Path(args.params))
    h = fc.hold_check(params)
    print(f"hold at {h['pressure_torr']:.2f} Torr (GV bypass {h['gvb_turns']:.4f} turns): Main Return {h['main_return_slm']:.2f} slm "
          f"(paper {h['paper_slm']}), heat carried {h['heat_carried_w']:.3f} W (paper {h['paper_w']}), Q_leak {h['q_leak_w']:.3f} W")
    d = fc.pump_down_check(params)
    for k in ("warm_293K", "cold_80K"):
        print(f"pump-down {k}: " + ", ".join(f"{t:g} Torr in {v:.1f} s (paper {d['paper_s'][t]:.0f} s)" for t, v in d[k].items()))
    rd = Path(args.out) / "replay"
    if rd.exists():
        print(fc.manifold_check(rd).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.greybox", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("replay", help="replay training episodes through the twin")
    rp.add_argument("--episodes", nargs="*", help="episode ids (default: every training episode)")
    rp.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    rp.add_argument("--params", default=str(DEFAULT_PATH), help="params.json (the priors if missing)")
    rp.add_argument("--constants", default=str(REPO / "outputs" / "actuators" / "constants.csv"))
    rp.add_argument("--out", default=str(REPO / "outputs" / "greybox"))
    rp.add_argument("--resistors", default=str(RESISTORS_PATH), help="resistor_curves.csv (built-in if missing)")
    rp.add_argument("--plot", action="store_true", help="also write <episode>_resistors.png")
    rs = sub.add_parser("resistors", help="fit the level-resistor curves on train (L06 + L07)")
    rs.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    rs.add_argument("--out", default=str(REPO / "outputs" / "greybox"))
    ft = sub.add_parser("fit", help="stage-1 physics fit on L06 + L07 (2-hour rollouts)")
    ft.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    ft.add_argument("--constants", default=str(REPO / "outputs" / "actuators" / "constants.csv"))
    ft.add_argument("--resistors", default=str(RESISTORS_PATH), help="resistor_curves.csv (built-in if missing)")
    ft.add_argument("--out", default=str(REPO / "outputs" / "greybox"))
    ft.add_argument("--seed", type=int, default=0, help="seed of the window subset (--max-windows)")
    ft.add_argument("--max-windows", type=int, default=None, help="fit a seeded random subset of this many windows")
    ft.add_argument("--max-nfev", type=int, default=30, help="optimiser iterations (function evaluations)")
    ft.add_argument("--workers", type=int, default=8, help="processes for the rollouts")
    ft.add_argument("--window-steps", type=int, default=120, help="steps (minutes) per window")
    ft.add_argument("--stride", type=int, default=60, help="minutes between window starts")
    ft.add_argument("--init", default=None, help="start from this params.json (default: the priors)")
    ft.add_argument("--quiet", action="store_true")
    ck = sub.add_parser("checks", help="hold-time, pump-down and manifold checks of the fitted parameters")
    ck.add_argument("--params", default=str(DEFAULT_PATH))
    ck.add_argument("--out", default=str(REPO / "outputs" / "greybox"), help="folder with replay/ (manifold check)")
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        return cmd_replay(args, rp)
    if args.cmd == "resistors":
        return cmd_resistors(args)
    if args.cmd == "checks":
        return cmd_checks(args)
    if args.cmd == "fit":
        return cmd_fit(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
