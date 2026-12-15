"""Checks of the wall node and the dry fridge gas (#39): the pump-down check and the cold-fill replay plot.

    python -m fridge_twin.greybox.wall_report pumpdown            # -> outputs/greybox/pumpdown.md
    python -m fridge_twin.greybox.wall_report coldfill --trace outputs/greybox/replay/E001.parquet \\
        --start "2024-06-06 08:30" --end "2024-06-06 20:40" [--before <tracer replay>.parquet]

`pumpdown` times the twin's own pumping model on the dry, empty fridge from 1 atm (reported against the ASME
paper's 26 s to 20 Torr and 4 min 14 s to 1.3 Torr; not a test). `coldfill` plots a replay (from
`python -m fridge_twin.greybox replay`) over a window: nose level, Ann-Plate Top, fridge pressure and T_wall, the
recording beside the twin, with the target Cernox (train.parquet; it sits in the nose and reads the wall when it
is dry) as the reference for T_wall, and optionally an older replay of the same episode (e.g. the #37 tracer).
Only train.parquet is read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import wall  # noqa: E402
from .params import DEFAULT_PATH, load_params  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REC, TWIN, BEFORE, CERNOX = "#257de0", "#f47230", "#9c9c9c", "#2a9d5c"
INK, GRID = "#333333", "#dddddd"
PAPER_S = {20.0: 26.0, 1.3: 254.0}


def pumpdown_report(params_path: Path, out: Path) -> str:
    p = load_params(params_path)
    lines = ["# Pump-down check (#39)", "",
             "Dry, empty fridge gas volume (`fridge_gas_volume_l` = %.1f L) pumped from 760 Torr through the GV bypass"
             " fully open (boosters off, gate valve shut: phase 1), no inflow; the twin's own pumping model integrated"
             " at 10 ms. ASME paper: 1 atm -> 20 Torr in ~26 s, -> 1.3 Torr in ~4 min 14 s. Reported, not asserted."
             % p.fridge_gas_volume_l, "",
             "| gas temperature | to 20 Torr (s) | paper | to 1.3 Torr (s) | paper |", "|---|---|---|---|---|"]
    for t_gas in (293.15, 80.0, 10.0):
        t = wall.pump_down_times_s(p, t_gas=t_gas)
        lines.append(f"| {t_gas:.0f} K | {t[20.0]:.1f} | {PAPER_S[20.0]:.0f} | {t[1.3]:.1f} | {PAPER_S[1.3]:.0f} |")
    lines += ["", "The twin pumps the 22 L volume one to two orders of magnitude faster than the paper reports. The "
              "GV-bypass conductance was fitted on hold minutes at 1-10 Torr (C grows as 1 + P/0.85 Torr), so its "
              "extrapolation to 1 atm is the weak point; the paper's pump-down also includes the pumping lines and "
              "the turret volume, and gas desorbing from the cold surfaces. A fit (#41) that wants the pump-down "
              "would need a viscous-flow cap on C_gvb or a larger effective volume.", ""]
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text


def _cernox(dataset: Path, index: pd.DatetimeIndex) -> pd.Series:
    d = pd.read_parquet(dataset / "train.parquet", columns=["phys__cernox7_k", "phys__cernox8_k"])
    c = d.loc[index.min():index.max()].median(axis=1)
    return c.where(c > 0)


def plot_coldfill(trace: pd.DataFrame, out: Path, title: str, cernox: pd.Series | None = None,
                  before: pd.DataFrame | None = None) -> None:
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    panels = (("obs__nose_lhe_pct", "nose level (%)", False), ("obs__ann_plate_top_ohm", "Ann-Plate Top (Ohm)", False),
              ("obs__fridge_1000_torr", "fridge pressure (Torr)", True))
    for a, (ch, label, log) in zip(ax, panels):
        a.plot(trace.index, trace[f"rec__{ch}"], color=REC, lw=1.6, label="recorded")
        if before is not None:
            a.plot(before.index, before[f"twin__{ch}"], color=BEFORE, lw=1.2, ls="--", label="twin before (#37 tracer)")
        a.plot(trace.index, trace[f"twin__{ch}"], color=TWIN, lw=1.6, label="twin (wall node)")
        a.set_ylabel(label)
        if log:                                  # a dry fridge with no inflow pumps toward 0 Torr: floor the axis
            a.set_yscale("log")
            a.set_ylim(1e-3, 2e3)
    a = ax[3]
    if cernox is not None and cernox.notna().any():
        a.plot(cernox.index, cernox, color=CERNOX, lw=1.4, label="target Cernox (recorded; wall when nose dry)")
    a.plot(trace.index, trace["x__t_wall_k"], color=TWIN, lw=1.6, label="twin T_wall")
    a.plot(trace.index, trace["x__t_bath_k"], color=TWIN, lw=1.0, ls=":", label="twin T_bath")
    a.set_ylabel("temperature (K)")
    a.set_yscale("log")
    for a in ax:
        a.grid(color=GRID, lw=0.6)
        a.legend(loc="best", fontsize=8, frameon=False)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].set_title(title, color=INK, loc="left")
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=trace.index.tz))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.greybox.wall_report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pd_ = sub.add_parser("pumpdown", help="pump-down check against the ASME paper")
    pd_.add_argument("--params", default=str(DEFAULT_PATH))
    pd_.add_argument("--out", default=str(REPO / "outputs" / "greybox" / "pumpdown.md"))
    cf = sub.add_parser("coldfill", help="plot a cold fill from a replay parquet")
    cf.add_argument("--trace", required=True)
    cf.add_argument("--before", help="an older replay of the same episode, drawn dashed")
    cf.add_argument("--start")
    cf.add_argument("--end")
    cf.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"))
    cf.add_argument("--out", help="PNG (default outputs/greybox/replay/<episode>_coldfill.png)")
    args = ap.parse_args(argv)
    if args.cmd == "pumpdown":
        print(pumpdown_report(Path(args.params), Path(args.out)))
        return 0
    trace = pd.read_parquet(args.trace).loc[args.start:args.end]
    before = pd.read_parquet(args.before).loc[args.start:args.end] if args.before else None
    eid = Path(args.trace).stem
    out = Path(args.out) if args.out else REPO / "outputs" / "greybox" / "replay" / f"{eid}_coldfill.png"
    plot_coldfill(trace, out, f"{eid}: cold fill, twin with the wall node (#39) vs recording",
                  _cernox(Path(args.dataset), trace.index), before)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
