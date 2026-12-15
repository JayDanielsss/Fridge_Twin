"""Replay plots of the level resistors with their wet/dry crossings marked (#38).

One PNG per replayed episode: a top panel with the twin's column volume against the sensor marks (and the recorded
nose level), then one panel per resistor, recording beside twin. A wet/dry crossing is where a sensor changes state:
- twin: the column volume crosses the sensor's mark (`x__v_col_l` vs column.MARK_VOLUME_L);
- recording: the reading crosses its wet curve at the recorded bath temperature minus ADR-0006's 30 Ohm margin.
Separator and Baffle sensors are never covered in L06 + L07, so they normally show no crossing.
A thin grey line is the thermometer model driven by the recording (recorded flows and bath temperature, recorded
wet minutes; fit_resistors.on_recording): it shows the thermometer model's own error apart from the liquid physics'.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..dataset.setpoint import fridge_pressure  # noqa: E402
from ..dataset.vapour import its90_t  # noqa: E402
from ..labels.wet import MARGIN_OHM  # noqa: E402
from .fit_resistors import on_recording  # noqa: E402
from .resistors import SENSORS, ResistorModel  # noqa: E402

REC, TWIN = "#257de0", "#f47230"          # categorical slots 1 and 2 (recording, twin)
INK, GRID = "#333333", "#dddddd"
DIAG = "#9c9c9c"                          # the thermometer model on the recorded drive (diagnostic)


def crossings(wet: pd.Series) -> pd.DatetimeIndex:
    """Times where a boolean wet series changes value."""
    w = wet.astype(bool).to_numpy()
    return wet.index[1:][w[1:] != w[:-1]]


def recorded_bath_t(trace: pd.DataFrame) -> pd.Series:
    p = fridge_pressure(trace["rec__obs__fridge_1000_torr"], trace["rec__obs__fridge_100_torr"])
    return pd.Series(its90_t(p.to_numpy(float)), index=trace.index)


def wet_flags(trace: pd.DataFrame, model: ResistorModel) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Per sensor: (recorded wet, twin wet) per minute."""
    t_rec = recorded_bath_t(trace)
    v = trace["x__v_col_l"].copy()
    v.iloc[0] = np.nan                                   # row 0 is the reset row (no extras)
    v = v.bfill()
    out = {}
    for s in SENSORS:
        c = model.curves[s.name]
        thr = pd.Series([c.r_ohm(t) if np.isfinite(t) else np.nan for t in t_rec], index=trace.index) - MARGIN_OHM
        rec = (trace[f"rec__{s.channel}"] >= thr) & thr.notna() & (s.node == "wall")
        out[s.name] = (rec, v >= s.mark_l)
    return out


def plot_resistors(trace: pd.DataFrame, episode_id: str, model: ResistorModel, path: Path) -> dict[str, dict]:
    """Write the plot; return per sensor the crossing times (recorded, twin) and the twin's MAE (Ohm)."""
    flags = wet_flags(trace, model)
    rec_frame = pd.DataFrame({"der__fridge_t_k": recorded_bath_t(trace).to_numpy(), "lbl__episode_id": episode_id,
                              **{c: trace[f"rec__{c}"].to_numpy() for c in
                                 ["obs__main_return_slm", "obs__separator_return_slm"] + [s.channel for s in SENSORS]}},
                             index=trace.index)
    diag = on_recording(rec_frame, model)
    fig, axes = plt.subplots(len(SENSORS) + 1, 1, figsize=(13, 2.1 * (len(SENSORS) + 1)), sharex=True,
                             constrained_layout=True)
    t = trace.index
    ax = axes[0]
    ax.plot(t, trace["x__v_col_l"], color=TWIN, lw=1.5, label="twin column volume (L)")
    ax.plot(t, trace["rec__obs__nose_lhe_pct"] / 100.0 * 2.4, color=REC, lw=1.5,
            label="recorded nose level x 2.4 L (probe range)")
    for s in SENSORS[:3]:
        ax.axhline(s.mark_l, color=GRID, lw=1, zorder=0)
        ax.text(t[0], s.mark_l, f" {s.name}", fontsize=7, color=INK, va="bottom")
    ax.set_ylim(0, max(8.5, float(np.nanmax(trace["x__v_col_l"])) * 1.2))
    ax.set_ylabel("L")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False, ncol=2)
    ax.set_title(f"{episode_id}: level resistors, recording vs twin; vertical lines are wet/dry crossings "
                 f"(blue dotted: recorded, orange dashed: twin)", fontsize=10, loc="left")
    summary = {}
    for ax, s in zip(axes[1:], SENSORS):
        rec, twin = trace[f"rec__{s.channel}"], trace[f"twin__{s.channel}"]
        ax.plot(t, rec, color=REC, lw=1.5, label="recorded")
        ax.plot(t, twin, color=TWIN, lw=1.5, label="twin")
        ax.plot(t, diag[s.channel], color=DIAG, lw=1.0, label="thermometer model on recorded drive")
        wr, wt = flags[s.name]
        cr, ct = crossings(wr), crossings(wt)
        for x in cr:
            ax.axvline(x, color=REC, lw=1, ls=":")
        for x in ct:
            ax.axvline(x, color=TWIN, lw=1, ls="--")
        ok = rec.notna()
        mae = float((twin[ok] - rec[ok]).abs().iloc[1:].mean())
        mae_diag = float((diag[s.channel][ok] - rec[ok]).abs().iloc[1:].mean())
        ax.set_ylabel("Ohm")
        ax.set_title(f"{s.name}  (MAE: twin {mae:.1f} Ohm, model on recorded drive {mae_diag:.1f} Ohm; "
                     f"crossings: recorded {len(cr)}, twin {len(ct)})", fontsize=9, loc="left")
        summary[s.name] = {"recorded_crossings": list(cr), "twin_crossings": list(ct), "mae_ohm": mae,
                           "mae_on_recording_ohm": mae_diag}
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=t.tz))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return summary
