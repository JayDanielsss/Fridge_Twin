"""The black-box twin's cross-validation report (#7): `outputs/blackbox/report.md` and its plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..util import md_table, short_name  # noqa: E402
from .config import FAMILIES  # noqa: E402

REC, COLORS = "#333333", {"gru": "#257de0", "transformer": "#f47230"}
PERSIST = "#9c9c9c"
KEY = ("obs__nose_lhe_pct", "obs__fridge_1000_torr", "obs__return_manifold_psi")

BUILDER_CALLS = [
    "Valve inputs: stage 1 uses the recorded pots as both the minute mean and the end position; stage 2 and every "
    "evaluation use the environment's valve motion from the recorded commands (`ReplayPolicy` through `FillEnv`).",
    "Separator input: the recorded set point, forward-filled and snapped to the allowed set points, as `ReplayPolicy`.",
    "Inputs with NaN: the last valid value, else the training median; a non-positive log reading is the mean.",
    "Magnet level: stage 1 reads the recorded level; stage 2 and the environment use the bookkept level "
    "(recorded minus the twin's cumulative draw plus the operator's).",
    "Fill oversampling: `fill_window_frac` of the training windows are drawn from windows that contain a fill, the "
    "rest uniformly, so at least that share contain a fill (the natural share is given below).",
    "Folds: greedy by episode, boil-off episodes first, then cold fills and length; each outer fold is held out, the "
    "next fold early-stops, the other three train. The final model trains on all episodes for the median best "
    "epochs of the folds.",
    "Gradient-norm clipping 1.0; the change head starts at 0.1 x its initial weights (near persistence).",
    "Rollouts continue past a fail state (replay accuracy).",
    "Bounds: every standardised output and input is kept within ±10 training standard deviations; Fridge/1000 is "
    "clipped at its gauge's 1000 Torr full scale.",
    "lhe_drawn: a ReLU head, so idle minutes draw exactly 0; stage 2 applies the environment's magnet bookkeeping "
    "inside the rollout, so the magnet-level input shifts as it does in `FillEnv`.",
]


def _pool(g: pd.DataFrame) -> pd.Series:
    n = g["n"].to_numpy(float)
    w = n / n.sum() if n.sum() else n
    return pd.Series({"mae": float((g["mae"] * w).sum()), "rmse": float(np.sqrt((g["rmse"] ** 2 * w).sum())),
                      "persistence_mae": float((g["persistence_mae"] * w).sum()), "n": int(n.sum())})


def _fmt(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}")
    return df


def _families(out: Path) -> list[str]:
    return [f for f in FAMILIES if (out / f).is_dir()]


def plot_rollouts(out: Path, episode: str, families: list[str], label: str) -> Path | None:
    traces = {f: out / "rollouts" / f / f"{episode}.parquet" for f in families}
    traces = {f: pd.read_parquet(p) for f, p in traces.items() if p.exists()}
    if not traces:
        return None
    first = next(iter(traces.values()))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, c in zip(axes, ("obs__nose_lhe_pct", "obs__fridge_1000_torr")):
        ax.plot(first.index, first[f"rec__{c}"], color=REC, lw=1.2, label="recorded")
        ax.axhline(first[f"rec__{c}"].iat[0], color=PERSIST, lw=0.8, ls="--", label="persistence")
        for f, tr in traces.items():
            ax.plot(tr.index, tr[c], color=COLORS[f], lw=1.0, label=f)
        ax.set_ylabel(short_name(c))
        ax.grid(color="#dddddd", lw=0.5)
        if c.endswith("_torr"):
            ax.set_yscale("log")
    axes[0].legend(loc="best", fontsize=8, frameon=False)
    axes[0].set_title(f"{episode} ({label}): whole-episode open-loop rollout, held-out fold")
    fig.tight_layout()
    p = out / "plots" / f"rollout_{episode}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def plot_horizon(out: Path, families: list[str]) -> Path | None:
    from .evaluate import mae_curve
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    drew = False
    for ax, c in zip(axes, ("obs__nose_lhe_pct", "obs__fridge_1000_torr")):
        for f in families:
            p = out / f"horizon_{f}.parquet"
            if not p.exists():
                continue
            cur = mae_curve(pd.read_parquet(p), c)
            ax.plot(cur.index, cur["twin_mae"], color=COLORS[f], label=f)
            ax.plot(cur.index, cur["persistence_mae"], color=PERSIST, ls="--", label="persistence" if f == families[0] else None)
            drew = True
        ax.set_xlabel("minutes after the rollout start")
        ax.set_ylabel(f"MAE {short_name(c)}")
        ax.grid(color="#dddddd", lw=0.5)
    if not drew:
        plt.close(fig)
        return None
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = out / "plots" / "horizon_mae.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def write_report(out: Path) -> Path:
    out = Path(out)
    fams = _families(out)
    folds = pd.read_csv(out / "folds.csv")
    m = pd.read_csv(out / "metrics.csv", dtype={"horizon": str})
    lhe = pd.read_csv(out / "lhe_fill.csv") if (out / "lhe_fill.csv").exists() else pd.DataFrame()
    hz = pd.read_csv(out / "horizons.csv") if (out / "horizons.csv").exists() else pd.DataFrame()
    L = ["# Black-box fill twin (#7): cross-validated report", "",
         "Trained and validated on L06 + L07 only (L08 is never read). Every error is a held-out episode's, from "
         "the fold model that never saw it, beside the persistence baseline. A fair, standard learned baseline, "
         "not a tuned one.", ""]

    # data limits
    n_by_load = folds.groupby("load").size().to_dict() if "load" in folds else {}
    L += ["## Data limits", "",
          f"- {len(folds)} episodes ({', '.join(f'{k}: {v}' for k, v in n_by_load.items())}), "
          f"{int(folds['minutes'].sum())} minutes.",
          f"- {int(folds['top_ups'].sum())} top-ups and {int(folds['cold_fills'].sum())} cold fills; "
          f"{int(folds['has_boiloff'].sum())} episodes with boil-off cooling. Cold fills and boil-off are case "
          "studies, not statistics: their per-type rows rest on a handful of events.", "",
          md_table(folds)]
    per = folds.groupby("fold").agg(episodes=("episode", "size"), top_ups=("top_ups", "sum"),
                                    cold_fills=("cold_fills", "sum"), boiloff_episodes=("has_boiloff", "sum"))
    per["note"] = [", ".join(n for n, bad in (("no cold fill", r.cold_fills == 0), ("no boil-off", r.boiloff_episodes == 0),
                                             ("no top-up", r.top_ups == 0)) if bad) for r in per.itertuples()]
    L += ["### Which folds hold what", "",
          "Each fold is held out once; a fold with no cold fill or boil-off adds no such rows to the per-type tables.",
          "", md_table(per), ""]

    # defaults
    L += ["## Defaults and builder calls", ""]
    cfgs = {f: json.loads((out / f / "fold_0" / "config.json").read_text()) for f in fams
            if (out / f / "fold_0" / "config.json").exists()}
    if cfgs:
        keys = list(next(iter(cfgs.values())))
        L += [md_table(pd.DataFrame({"setting": keys, **{f: [cfgs[f].get(k) for k in keys] for f in cfgs}})), ""]
    for f in fams:
        s = out / f / "sampling.json"
        if s.exists():
            v = json.loads(s.read_text())
            L.append(f"- {f}: natural share of {v['window_min']}-min training windows that contain a fill: "
                     f"{v['natural_fill_share']:.2f} (floor set to {v['fill_window_frac']:.2f}).")
    L += [f"- {c}" for c in BUILDER_CALLS] + [""]

    # one-step vs rollout
    L += ["## Error: one-step vs whole-episode rollout", "",
          "MAE in physical units, pooled over held-out episodes (weighted by minutes). The one-step error feeds the "
          "recorded previous minute (teacher forcing); the whole-episode error is open loop from minute 0. Only the "
          "rollout error says how good the twin is.", ""]
    sel = m[(m["minute_type"] == "all") & m["horizon"].isin(["one_step", "episode"])]
    if len(sel):
        t = sel.groupby(["channel", "family", "horizon"]).apply(_pool, include_groups=False).reset_index()
        t = t.pivot_table(index="channel", columns=["family", "horizon"], values=["mae", "persistence_mae"])
        t.columns = [f"{f} {h} {'persistence ' if v.startswith('pers') else ''}MAE" for v, f, h in t.columns]
        t = t[[c for c in t.columns if "one_step persistence" not in c
               and not ("persistence" in c and not c.startswith(fams[0]))]]
        t = t.rename(columns={f"{fams[0]} episode persistence MAE": "episode persistence MAE"})
        t.index = [short_name(c) for c in t.index]
        t.index.name = "channel"
        L += [md_table(_fmt(t)), ""]

    # per type
    L += ["## Per-type error", "",
          "MAE at exactly h minutes after a cold rollout start, beside persistence. Fill rows: every rollout started "
          "10 min before a fill of that type opens (at h = 30 min and later the fill is usually over: this is the "
          "fill and what follows). Hold and boil-off rows: rollouts started every 60 min, by the minute's type at h. "
          "`episode`: every minute of the whole-episode rollouts. n = scored rollouts (horizons) or minutes "
          "(episode).", ""]
    for c in KEY:
        s = m[(m["channel"] == c) & m["horizon"].isin(["30", "60", "180", "episode"])]
        if not len(s):
            continue
        t = s.groupby(["minute_type", "horizon", "family"]).apply(_pool, include_groups=False).reset_index()
        t = t.pivot_table(index=["minute_type", "horizon"], columns="family", values=["mae", "persistence_mae", "n"])
        t.columns = [f"{f} {v}" for v, f in t.columns]
        keep = [c2 for c2 in t.columns if not (c2.endswith("persistence_mae") and not c2.startswith(fams[0]))]
        t = t[keep].rename(columns={f"{fams[0]} persistence_mae": "persistence MAE",
                                    **{f"{f} mae": f"{f} MAE" for f in fams}})
        t = t[[c2 for c2 in t.columns if not c2.endswith(" n") or c2.startswith(fams[0])]]
        t = t.rename(columns={f"{fams[0]} n": "n"})
        L += [f"### {short_name(c)}", "", md_table(_fmt(t)), ""]

    # trustworthy horizon
    L += ["## Trustworthy horizon", "",
          "On the rollouts started every 60 min: the last minute before the twin's MAE exceeds persistence's for 15 "
          "consecutive minutes. 0: worse from the first minute; > 180: never lost within 3 h.", ""]
    if len(hz):
        t = hz.copy()
        t["trustworthy_h"] = t["trustworthy_h"].map(lambda v: "> 180" if pd.isna(v) else str(int(v)))
        t = t.pivot(index="channel", columns="family", values="trustworthy_h")
        t.index = [short_name(c) for c in t.index]
        t.index.name = "channel"
        L += [md_table(t), ""]
    p = plot_horizon(out, fams)
    if p:
        L += [f"![MAE against horizon]({p.relative_to(out)})", ""]

    # fold spread
    L += ["## Fold spread", "", "Whole-episode MAE per held-out episode: min / median / max.", ""]
    s = m[(m["horizon"] == "episode") & (m["minute_type"] == "all") & m["channel"].isin(KEY)]
    if len(s):
        t = s.groupby(["channel", "family"])["mae"].agg(["min", "median", "max"]).reset_index()
        t["channel"] = t["channel"].map(short_name)
        L += [md_table(_fmt(t)), ""]

    # lhe
    L += ["## lhe_drawn per fill", "",
          "The twin's LHe drawn over each held-out fill against the operator's estimate (litres).", ""]
    if len(lhe):
        tot = lhe.groupby("family").agg(fills=("fill_id", "size"), twin_l=("twin_l", "sum"),
                                        operator_l=("operator_l", "sum")).reset_index()
        known = lhe.dropna(subset=["operator_l"])
        err = known.assign(abs_err=(known["twin_l"] - known["operator_l"]).abs()).groupby(
            ["family", "fill_type"])["abs_err"].agg(["mean", "size"]).reset_index()
        L += [md_table(_fmt(tot)), "", "Mean absolute error per fill type:", "", md_table(_fmt(err)), "",
              "<details><summary>Every fill</summary>", "", md_table(_fmt(lhe)), "</details>", ""]

    # plots
    L += ["## Rollout plots", ""]
    picks = []
    b = folds[folds["has_boiloff"]]
    c = folds[(folds["cold_fills"] > 0) & ~folds["has_boiloff"]]
    t = folds[(folds["top_ups"] > 0) & (folds["cold_fills"] == 0)]
    for df, label in ((t, "top-ups"), (c, "cold fill"), (b, "boil-off")):
        if len(df):
            picks.append((df["episode"].iat[0], label))
    for eid, label in picks:
        p = plot_rollouts(out, eid, fams, label)
        if p:
            L += [f"![{eid}]({p.relative_to(out)})", ""]
    path = out / "report.md"
    path.write_text("\n".join(L) + "\n")
    return path
