"""report.md, constants.csv and plots for the actuator characterization.

Each characterization step is a function `step(ctx) -> Section`: it computes, writes its own tables and plots
into `ctx.out`, and returns its Markdown and constants. `write_outputs` joins the sections into one
`report.md` and one `constants.csv`. A new module (interlocks, lags, pid, priming) adds one `*_section`
function here and one line to `STEPS` in `__main__`; nothing existing changes.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import sources as S  # noqa: E402
from ..util import md_table  # noqa: E402
from . import Context  # noqa: E402
from . import speeds as V  # noqa: E402
from .constants import Constant, write_constants  # noqa: E402

INK = "#333333"
OPEN, CLOSE = "#257de0", "#ec4647"


@dataclass
class Section:
    title: str
    body: str                                   # Markdown below the title
    constants: list[Constant] = field(default_factory=list)


def _summary(moves: pd.DataFrame) -> pd.DataFrame:
    """Median, IQR and n of speed and delay per valve x direction."""
    rows = []
    for (valve, direction), g in moves.groupby(["valve", "direction"]):
        s = g.speed_turns_s
        rows.append(dict(valve=valve, direction=direction, n=len(g), median_turns_s=round(s.median(), 4),
                         q25=round(s.quantile(0.25), 4), q75=round(s.quantile(0.75), 4),
                         delay_median_s=round(g.delay_s.median(), 2)))
    return pd.DataFrame(rows, columns=["valve", "direction", "n", "median_turns_s", "q25", "q75", "delay_median_s"])


def plot_valve_moves(moves: pd.DataFrame, example: pd.DataFrame | None, path: Path) -> None:
    """Left: speed of every move per valve x direction. Right: the largest recorded move, command and pot."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, (valve, direction) in enumerate([(v, d) for v in ("rv", "bv") for d in ("open", "close")]):
        g = moves[(moves.valve == valve) & (moves.direction == direction)] if len(moves) else moves
        if len(g):
            a.scatter(i + rng.uniform(-0.15, 0.15, len(g)), g.speed_turns_s, s=14, alpha=0.6,
                      color=OPEN if direction == "open" else CLOSE)
            a.hlines(g.speed_turns_s.median(), i - 0.3, i + 0.3, color=INK, lw=2)
    a.set_xticks(range(4), ["RV open", "RV close", "BV open", "BV close"])
    a.set_ylabel("speed (turns/s)")
    a.set_title("Valve speed per move (bar = median)", color=INK)
    if example is not None and len(example):
        s = (example.index - example.index[0]).total_seconds()
        b.plot(s, example.iloc[:, 0], color=INK, lw=1, label="command")
        b.plot(s, example.iloc[:, 1], color=OPEN, lw=1.5, label="pot")
        b.set_xlabel(f"seconds from {example.index[0]:%Y-%m-%d %H:%M:%S}")
        b.set_ylabel("turns")
        b.legend(frameon=False)
    b.set_title("Largest move", color=INK)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def valve_speed_section(ctx: Context) -> Section:
    """Valve speeds (run, bypass, GV bypass) and the clock check, from the raw files of the train windows."""
    valve = _raw_over_windows(ctx, "fridge_valve")
    gvb_raw = _raw_over_windows(ctx, "GVBypass")
    parts = []
    for tag, cmd, pot in (("rv", "Run Valve", "RV Pot"), ("bv", "Bypass Valve", "BV Pot")):
        parts.append(V.valve_moves(valve, cmd, pot, valve=tag))
    moves = pd.concat(parts, ignore_index=True)
    gvb = V.gvb_moves(gvb_raw)
    moves.to_csv(ctx.out / "valve_moves.csv", index=False)

    store = _store_pot(ctx)
    clock = V.clock_check(valve["RV Pot"], store)
    if not clock["ok"] and clock["n_minutes"]:
        raise RuntimeError(f"Clock check failed: raw RV Pot minute means differ from the store by a median of "
                           f"{clock['median_abs_diff']:.3f} turns (limit {clock['tol']}). A UTC/Central slip?")

    example = None
    if len(moves):
        big = moves.loc[moves.d_turns.abs().idxmax()]
        pair = ("Run Valve", "RV Pot") if big.valve == "rv" else ("Bypass Valve", "BV Pot")
        example = valve.loc[big.t_cmd - pd.Timedelta(seconds=20):big.t_cmd + pd.Timedelta(seconds=90), list(pair)]
    plot_valve_moves(moves, example, ctx.out / "plots" / "valve_moves.png")

    consts = V.speed_constants(moves, gvb)
    gv = gvb.speed_turns_s
    gv_row = (f"n = {len(gv)}, max {gv.max():.3f}, median {gv.median():.3f} turns/s (IQR "
              f"{gv.quantile(0.25):.3f}-{gv.quantile(0.75):.3f})") if len(gv) else "no runs"
    check = (f"{clock['n_minutes']} minutes compared, median |raw minute mean - store mean| = "
             f"{clock['median_abs_diff']:.4f} turns (limit {clock['tol']}): "
             f"{'OK' if clock['ok'] else 'NO OVERLAP' if not clock['n_minutes'] else 'FAILED'}")
    body = "\n".join([
        f"Raw files: {len(valve)} fridge_valve and {len(gvb_raw)} GVBypass samples (about 1.6 s) from the "
        "L06 + L07 days. A move is a command change of at least 0.2 turns; speed = 0.8 * |d pot| / (10-90 % time).",
        "", f"**Clock check (raw vs store, RV Pot):** {check}", "",
        "### Run and bypass valves", "", md_table(_summary(moves), "_no moves_\n"),
        "### Constants", "", md_table(pd.DataFrame([vars(c) for c in consts if c.name.startswith(("rv_", "bv_", "valve_"))])
                                       .drop(columns=["unit"])), "",
        "### GV bypass (no command channel)", "", gv_row + ". The max is the motor speed.", "",
        "![valve moves](plots/valve_moves.png)", ""])
    return Section("Valve speeds", body, consts)


def _raw_over_windows(ctx: Context, subsystem: str) -> pd.DataFrame:
    """Raw frames of every train window, joined (a day shared by two windows is read once)."""
    frames = [S.raw_cryo(ctx.root, subsystem, a, b) for a, b in ctx.windows]
    df = pd.concat(frames)
    return df[~df.index.duplicated()].sort_index()


def _store_pot(ctx: Context) -> pd.Series:
    """The store's 1-minute RV Pot from the train split (the same channel as the raw RV Pot)."""
    return pd.read_parquet(ctx.dataset / "train.parquet", columns=["act__rv_pos_turns"])["act__rv_pos_turns"]


def write_outputs(ctx: Context, sections: list[Section], argv: list[str]) -> dict[str, Path]:
    """Join the sections into report.md and constants.csv under `ctx.out`."""
    consts = [c for s in sections for c in s.constants]
    write_constants(consts, ctx.out / "constants.csv")
    head = ["# Actuator characterization (#4)", "",
            f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `{' '.join(['python -m fridge_twin.actuators', *argv])}`. "
            "Train loads only (L06, L07); L08 and the test split are never read.", ""]
    parts = [f"## {s.title}\n\n{s.body}" for s in sections]
    (ctx.out / "report.md").write_text("\n".join(head) + "\n" + "\n".join(parts))
    return {"constants": ctx.out / "constants.csv", "report": ctx.out / "report.md"}
