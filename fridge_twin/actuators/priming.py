"""Separator priming (#29): how long the separator must run before a fill, defined by its effect on the fill.

Per fill in the train loads: precool = minutes the separator set point sat at or above 20 slm, continuously, right
before the valve opened; dead time = minutes from the opening to Ann-Plate Top >= 1400 ohm (`lags.milestones`, same
refined opening). A fill whose Ann-Plate Top was already wet at the opening has no measurable dead time: it stays in
`priming.csv` with its flag and is left out of the fit. The knee is a one-breakpoint piecewise-linear fit of dead time
against precool, per fill type; if it is not clean the constant is the procedure value (`procedure_fallback`).
Set points above 20 slm (25 / 30 / 40) are counted, never fitted.

Time is handled by timestamp: the separator series sits on a full 1 min grid, so a missing minute ends a run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..util import MIN, md_table  # noqa: E402
from . import TRAIN_LOADS, Context, Section  # noqa: E402
from .constants import MIN_EVENTS, Constant  # noqa: E402
from .lags import milestones  # noqa: E402

SEP = "act__sep_setpoint_slm"
PRIME_SLM = 20.0                                  # the set point whose effect is measured
COUNT_SLM = (25, 30, 40)                          # reported as counts only
MIN_SIDE = 4                                      # fills needed on each side of the knee
FLAT_FRAC = 0.2                                   # slope after the knee within +-20 % of zero, as a fraction of the slope before
FALLBACK_MIN = {"top_up": 30.0, "cold_fill": 105.0}   # procedure: 30 min top-up, 90-120 min cold fill
TYPES = ("top_up", "cold_fill")
COLUMNS = ["fill_id", "type", "t_open", "sep_slm", "precool_min", "dead_ap_top_min", "ap_top_already", "outcome"]
NAMES = ("prime_minutes_top_up", "prime_minutes_cold_fill")


def _outcome(reached: pd.Series) -> pd.Series:
    """`filled` if the fill reached a target (Heat-Ex Bottom / Heat-Ex Top wet or nose 100 %), `not_reached` if the
    labels say `none`. Stall and flash to gas are not labelled per fill (a stall is a non-fill), so they are not derived."""
    return reached.map(lambda v: "unknown" if pd.isna(v) else ("not_reached" if v == "none" else "filled"))


def precool(df: pd.DataFrame, fills: pd.DataFrame, min_slm: float = PRIME_SLM) -> pd.DataFrame:
    """Per fill: the separator set point just before the opening, minutes it ran at >= `min_slm` without a break before
    the opening minute, dead time to Ann-Plate Top, its already-wet flag and the outcome. Fills outside `df` are skipped."""
    ms = milestones(df, fills)
    s = df[SEP][~df.index.duplicated()].sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1min", tz=s.index.tz))
    ok = (s >= min_slm).to_numpy()
    reached = fills.set_index("fill_id")["reached_target"] if "reached_target" in fills else pd.Series(dtype=object)
    rows = []
    for r in ms.itertuples():
        before = r.t_open - MIN
        n = 0
        if before in s.index:
            i = s.index.get_loc(before)
            while i - n >= 0 and ok[i - n]:
                n += 1
        rows.append(dict(fill_id=r.fill_id, type=r.type, t_open=r.t_open,
                         sep_slm=float(s.get(before, np.nan)), precool_min=n, dead_ap_top_min=r.ap_top_min,
                         ap_top_already=bool(r.ap_top_already), outcome=reached.get(r.fill_id, np.nan)))
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["outcome"] = _outcome(out["outcome"]) if len(out) else out["outcome"]
    return out


def knee(precool_df: pd.DataFrame) -> dict:
    """One-breakpoint piecewise-linear fit of dead time against precool (continuous hinge, least squares) over the fills
    with a measured dead time (already-wet fills left out). The breakpoint is searched between precool values with at
    least 4 fills on each side. Accepted if the dead time falls before the knee and the slope after it is within 20 %
    of zero (|slope_after| <= 20 % of |slope_before|)."""
    d = precool_df[~precool_df.ap_top_already.astype(bool)].dropna(subset=["precool_min", "dead_ap_top_min"])
    d = d.sort_values("precool_min")
    out = dict(knee_min=np.nan, slope_after=np.nan, slope_before=np.nan, n_before=0, n_after=0, accepted=False)
    x, y = d.precool_min.to_numpy(float), d.dead_ap_top_min.to_numpy(float)
    u = np.unique(x)
    best = None
    for k in (u[:-1] + u[1:]) / 2:
        nb, na = int((x < k).sum()), int((x >= k).sum())
        if nb < MIN_SIDE or na < MIN_SIDE:
            continue
        A = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - k)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ coef - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, k, coef, nb, na)
    if best is None:
        return out
    _, k, (a, b, c), nb, na = best
    out.update(knee_min=float(k), slope_before=float(b), slope_after=float(b + c), n_before=nb, n_after=na,
               accepted=bool(b < 0 and abs(b + c) <= FLAT_FRAC * abs(b)))
    return out


def priming_constants(precool_df: pd.DataFrame) -> list[Constant]:
    """`prime_minutes_<type>` per fill type from the 20 slm fills (set point <= 20 slm; fills at 25 / 30 / 40 slm are
    not in the fit): `measured` at the knee if accepted, else the procedure value with `procedure_fallback`.
    Plus `prime_fills_<n>_slm` counts, always `not_enough_data`."""
    fit = precool_df[precool_df.sep_slm <= PRIME_SLM]
    rows = []
    for t in TYPES:
        sub = fit[fit["type"] == t]
        k = knee(sub)
        n_fit = k["n_before"] + k["n_after"] if k["accepted"] else int((~sub.ap_top_already.astype(bool) & sub.dead_ap_top_min.notna()).sum())
        if k["accepted"] and n_fit >= MIN_EVENTS:
            rows.append(Constant(f"prime_minutes_{t}", k["knee_min"], "min", n_fit, np.nan,
                                 f"knee of dead time vs precool at {PRIME_SLM:g} slm ({t}); slope after {k['slope_after']:.2f} min/min", "measured"))
        else:
            rows.append(Constant(f"prime_minutes_{t}", FALLBACK_MIN[t], "min", n_fit, np.nan,
                                 f"no clean knee in {n_fit} fills with a measured dead time ({t}); procedure value", "procedure_fallback"))
    for slm in COUNT_SLM:
        n = int((precool_df.sep_slm == slm).sum())
        rows.append(Constant(f"prime_fills_{slm}_slm", float(n), "fills", n, np.nan,
                             f"fills opened with the separator at {slm} slm (count only)", "not_enough_data"))
    return rows


# --------------------------------------------------------------------------- plot and section

def plot_priming(tab: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, t in zip(axes, TYPES):
        sub = tab[tab["type"] == t]
        fit = sub[sub.sep_slm <= PRIME_SLM]
        k = knee(fit)
        meas = sub.dropna(subset=["dead_ap_top_min"])
        ax.scatter(meas[meas.sep_slm <= PRIME_SLM].precool_min, meas[meas.sep_slm <= PRIME_SLM].dead_ap_top_min,
                   color="#2c7fb8", label="dead time (<= 20 slm)")
        hi = meas[meas.sep_slm > PRIME_SLM]
        ax.scatter(hi.precool_min, hi.dead_ap_top_min, facecolors="none", edgecolors="#e08214", label="> 20 slm (not fitted)")
        wet = sub[sub.ap_top_already.astype(bool)]
        ax.plot(wet.precool_min, np.full(len(wet), 0.02), "|", color="grey", ms=10, transform=ax.get_xaxis_transform(),
                label=f"already wet ({len(wet)}, no dead time)")
        if k["accepted"]:
            ax.axvline(k["knee_min"], color="#c0392b", ls="--", label=f"knee {k['knee_min']:.0f} min")
        ax.set(xlabel="precool: minutes at >= 20 slm before the opening", ylabel="minutes to Ann-Plate Top wet",
               title=f"{t.replace('_', ' ')} ({len(sub)} fills)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def priming_section(ctx: Context) -> Section:
    """Priming table and knee per fill type from `train.parquet` and `fills.csv` (L06 + L07 fills only); writes
    priming.csv and plots/priming.png into `ctx.out`."""
    need = {"train.parquet": ctx.dataset / "train.parquet", "fills.csv": ctx.labels / "fills.csv"}
    missing = [k for k, p in need.items() if not p.exists()]
    if missing:
        body = f"Skipped: input missing ({', '.join(missing)}). Run the dataset and labels tools first.\n"
        return Section("Separator priming", body, [
            Constant(n, np.nan, "min", 0, np.nan, "inputs missing", "not_enough_data") for n in NAMES])
    df = pd.read_parquet(need["train.parquet"])
    fills = pd.read_csv(need["fills.csv"], keep_default_na=False, na_values=[""])
    fills = fills[fills["load"].isin(TRAIN_LOADS)]
    tab = precool(df, fills)
    tab.to_csv(ctx.out / "priming.csv", index=False)
    plot_priming(tab, ctx.out / "plots" / "priming.png")
    const = priming_constants(tab)

    fit = tab[tab.sep_slm <= PRIME_SLM]
    rows = []
    for t in TYPES:
        sub = fit[fit["type"] == t]
        k = knee(sub)
        meas = sub[~sub.ap_top_already & sub.dead_ap_top_min.notna()]
        rows.append(dict(type=t, fills=int((tab["type"] == t).sum()), fitted_set=len(sub), already_wet=int(sub.ap_top_already.sum()),
                         measured_dead_time=len(meas), precool_median=sub.precool_min.median(), precool_max=sub.precool_min.max(),
                         knee_min=k["knee_min"], slope_before=k["slope_before"], slope_after=k["slope_after"],
                         n_before=k["n_before"], n_after=k["n_after"], accepted=k["accepted"]))
    ktab = pd.DataFrame(rows)
    counts = tab.groupby(["type", "outcome"]).size().rename("fills").reset_index()
    sep = tab.sep_slm.value_counts(dropna=False).sort_index().rename_axis("sep_slm").rename("fills").reset_index()
    cdf = pd.DataFrame([vars(c) for c in const])[["name", "value", "unit", "n_events", "spread", "method", "status"]]
    body = "\n".join([
        f"Train data only (L06 + L07 fills, {len(tab)} with data). Precool = minutes the separator set point stayed at or "
        f"above {PRIME_SLM:g} slm, without a missing minute, right before the valve opened (the refined opening of the "
        "milestones table). Dead time = minutes from the opening to Ann-Plate Top at 1400 ohm or more. A fill whose "
        "Ann-Plate Top was already wet at the opening has no dead time: it is in `priming.csv` with `ap_top_already` and "
        "is not in the fit. The knee is a continuous piecewise-linear fit with one breakpoint, searched with at least "
        f"{MIN_SIDE} fills on each side; it is accepted if dead time falls before the knee and the slope after it is "
        f"within {FLAT_FRAC:.0%} of zero (relative to the slope before). Only fills opened with the separator at "
        f"{PRIME_SLM:g} slm or less are fitted; 25 / 30 / 40 slm are counts. Otherwise the procedure value stands "
        "(30 min top-up, 105 min cold fill; the procedure says 90-120 min).", "",
        "### Knee per fill type", "", md_table(ktab.round(2)),
        "![priming](plots/priming.png)", "",
        "### Outcome", "",
        "`filled`: the labels say the fill reached a target (`reached_target` is Heat-Ex Bottom, Heat-Ex Top or nose 100 %); "
        "`not_reached`: `reached_target` is `none`. A fill stall is labelled as a non-fill and flash to gas is not labelled "
        "at all, so neither is derived per fill here.", "", md_table(counts),
        "### Separator set point at the opening", "", md_table(sep),
        "### Constants", "", md_table(cdf.round(3))])
    return Section("Separator priming", body, const)
