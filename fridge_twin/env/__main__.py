"""Run a policy over an episode of the fill-twin environment and write its trace (#5).

    python -m fridge_twin.env --episode E002                     # replay backend + operator policy
    python -m fridge_twin.env --episode E002 --policy random --seed 1
    python -m fridge_twin.env --episode E027 --setpoint 1.9 --out /tmp/env
    python -m fridge_twin.env --list                             # episode ids per split

Writes <out>/<episode>_<policy>.parquet (one row per step: observations, context, actions, valve positions,
LHe drawn, bookkeeping, fail states, interlock trips, reward parts) and <episode>_<policy>.md (summary).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..util import md_table
from .config import EnvConfig
from .core import FillEnv
from .episodes import CTX_FEATURES, OBS_CHANNELS, DatasetEpisodes
from .replay import ReplayBackend, ReplayPolicy

REPO = Path(__file__).resolve().parents[2]


def run_episode(env: FillEnv, episode, policy, setpoint_k: float | None = None, seed: int | None = None) -> pd.DataFrame:
    """Step `policy(step, obs) -> action` through the episode; one trace row per minute (row 0 = reset)."""
    obs, info = env.reset(seed=seed, options={"episode": episode, "setpoint_k": setpoint_k})
    rows = [_row(obs, info, None, 0.0)]
    done = False
    while not done:
        action = policy(env.t + 1, obs)
        obs, reward, term, trunc, info = env.step(action)
        rows.append(_row(obs, info, info["action_applied"], reward, term, trunc))
        done = term or trunc
    return pd.DataFrame(rows).set_index("time")


def _row(obs, info, applied, reward, term=False, trunc=False) -> dict:
    r = {"time": info["time"], "t": info["t"]}
    r.update({c: float(v) for c, v in zip(OBS_CHANNELS, obs["obs"])})
    r.update({f"ctx__{k}": float(v) for k, v in zip(CTX_FEATURES, obs["ctx"])})
    r["setpoint_k"] = float(obs["setpoint_k"][0])
    for k, v in (applied or {}).items():
        r[f"action__{k}"] = v
    r.update({"lhe_drawn_l": info["lhe_drawn"], "agent_cum_draw_l": info["agent_cum_draw_l"],
              "operator_cum_draw_l": info["operator_cum_draw_l"], "bath_t_k": info["bath_t_k"],
              "fail_states": ";".join(info["fault_labels"]["fail_states"]),
              "disturbances": ";".join(info["fault_labels"]["disturbances"]),
              "interlock_tripped": ";".join(info["interlock_tripped"]),
              "fill_type": info["events"].fill_type or "", "reward": reward,
              **{f"reward_{k}": v for k, v in info["reward_parts"].items()},
              "terminated": term, "truncated": trunc})
    return r


def summary(trace: pd.DataFrame, episode_id: str, policy: str, cfg: EnvConfig, unknown: list[str]) -> str:
    steps = trace.iloc[1:]
    fails = steps["fail_states"].str.split(";").explode()
    fails = fails[fails != ""].value_counts().rename_axis("fail_state").reset_index(name="steps")
    trips = steps["interlock_tripped"].str.split(";").explode()
    trips = trips[trips != ""].value_counts().rename_axis("interlock").reset_index(name="steps")
    end = "terminated" if steps["terminated"].any() else "truncated (end of episode)"
    lines = [f"# {episode_id}: {policy} policy", "",
             f"Steps: {len(steps)} ({trace.index[0]} to {trace.index[-1]}); ended {end}.",
             f"Setpoint: {trace['setpoint_k'].iat[0]:.2f} K. Return: {steps['reward'].sum():.1f} "
             f"(temp {steps['reward_temp'].sum():.1f}, LHe {steps['reward_lhe'].sum():.1f}, fail {steps['reward_fail'].sum():.1f}).",
             f"LHe drawn: agent {steps['agent_cum_draw_l'].iat[-1]:.2f} L, operator {steps['operator_cum_draw_l'].iat[-1]:.2f} L"
             + (f" (fills with no operator estimate, counted 0: {', '.join(unknown)})" if unknown else "") + ".",
             f"Interlocks: Heat-Ex Top {'on' if cfg.interlocks.heatex_top_enabled else 'off'}, "
             f"fill timer {'on' if cfg.interlocks.fill_timer_enabled else 'off'}.", "",
             "## Fail states (steps active)", "", md_table(fails), "## Interlock trips (steps)", "", md_table(trips)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.env", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", help="episode id, e.g. E002")
    ap.add_argument("--policy", choices=["replay", "random"], default="replay")
    ap.add_argument("--setpoint", type=float, default=None, help="temperature setpoint, K (default: the episode's inferred one)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    ap.add_argument("--constants", default=str(REPO / "outputs" / "actuators" / "constants.csv"))
    ap.add_argument("--out", default=str(REPO / "outputs" / "env"))
    ap.add_argument("--list", action="store_true", help="list episode ids per split")
    args = ap.parse_args(argv)

    eps = DatasetEpisodes(Path(args.dataset))
    if args.list:
        for split in ("train", "test"):
            print(f"{split}: {' '.join(eps.ids(split))}")
        return 0
    if not args.episode:
        ap.error("--episode is required")
    cfg = EnvConfig.from_constants(Path(args.constants)) if Path(args.constants).exists() else EnvConfig()
    episode = eps.get(args.episode)
    env = FillEnv(ReplayBackend(), eps, cfg)
    if args.policy == "replay":
        rp = ReplayPolicy(episode)
        policy = lambda step, obs: rp(step)  # noqa: E731
    else:
        env.action_space.seed(args.seed)
        policy = lambda step, obs: env.action_space.sample()  # noqa: E731
    trace = run_episode(env, episode, policy, args.setpoint, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.episode}_{args.policy}"
    trace.to_parquet(out / f"{stem}.parquet")
    (out / f"{stem}.md").write_text(summary(trace, args.episode, args.policy, cfg, env.op_draw_unknown))
    print(f"wrote {out / stem}.parquet and .md ({len(trace) - 1} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
