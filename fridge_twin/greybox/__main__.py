"""The grey-box fill twin's command line (#6). Subcommands grow with the sub-issues (fit #41, report #43).

    python -m fridge_twin.greybox replay --episodes E002 E003      # training episodes (L06 + L07) only
    python -m fridge_twin.greybox replay                           # every training episode

`replay` drives the twin inside `FillEnv` with the operator's recorded actions (`ReplayPolicy`) and writes
<out>/replay/<episode>.parquet: one row per minute (row 0 = reset) with `rec__<channel>` (recording),
`twin__<channel>` (twin), the twin's internal states as `x__<name>`, and `lhe_drawn_l` / `operator_draw_l`; plus
<out>/replay/summary.csv: per episode and channel, the twin's mean absolute error beside the persistence baseline
(the first minute held). Every recorded minute is replayed, even past a fail state the environment would end on.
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
    summaries = []
    for eid in ids:
        trace = replay_episode(eps.get(eid), GreyBoxBackend(params=params), cfg)
        trace.to_parquet(out / f"{eid}.parquet")
        summaries.append(summarise(trace, eid))
        s = summaries[-1].set_index("channel")
        print(f"{eid}: {len(trace) - 1} steps; nose MAE twin {s.at['obs__nose_lhe_pct', 'twin_mae']:.1f} % "
              f"vs persistence {s.at['obs__nose_lhe_pct', 'persistence_mae']:.1f} %")
    pd.concat(summaries).to_csv(out / "summary.csv", index=False)
    print(f"wrote {len(ids)} replays and summary.csv to {out}")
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
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        return cmd_replay(args, rp)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
