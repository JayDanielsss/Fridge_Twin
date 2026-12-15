"""Data card (Markdown) and set-point plots for the episode dataset."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .adapter import FRIDGE_100_SATURATION_TORR, FRIDGE_100_SWITCH_TORR  # noqa: E402
from .minute_labels import MODES, STALE_MIN_MINUTES  # noqa: E402
from .setpoint import NON_CAUSAL, fridge_pressure  # noqa: E402
from .vapour import SCALE_MIN  # noqa: E402
from ..util import md_table, true_runs  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODE_COLORS = {"pid": "#257de0", "manual": "#f47230", "unknown": "#9c9c9c"}
TE_COLOR = "#008a17"

KNOWN_ISSUES = [
    "**Insert 5** (`obs__insert_5_ohm`) reads open: a known bad channel.",
    "**Heat-Ex Top** is a known abnormal channel (Confluence 'How to identify the fridge LHe level'; ECL #5176, "
    "May 2024). Its chip reads higher than the others when wet: smooth plateaus of 1550-1600 ohm at ~2 K after "
    "fills reach it (Jun 15 2024 19:50, Jul 3 18:20), so do not judge it wet or dry by the other sensors' ohms. "
    "Its fault is spikes inside a minute (max-min up to ~1000 ohm, 23 minutes in L06-L08 with >= 300 ohm), mostly "
    "smoothed out in the 1-minute means; e.g. the 26 Jun 'discontinuous upticks' (ECL #5863, 06:15-06:40). Not flagged.",
    "**Separator Bottom and Ann-Plate Bar** are faulty sensors ('show wrong numbers', same Confluence page). "
    "Ann-Plate Bar is pinned at ~5052 ohm. Separator Bottom reads 64-70 ohm but tracks Separator Top: use it only "
    "standardised per channel, never with a resistor threshold (ADR-0003).",
    f"**Fridge/100** (`obs__fridge_100_torr`) saturates at {FRIDGE_100_SATURATION_TORR:g} Torr; at or above "
    f"{FRIDGE_100_SWITCH_TORR:g} Torr use Fridge/1000. `der__fridge_t_k` does this switch.",
    "**Cernox 7/8 and Insert 1-8** exist only on the production insert. They are blanked (NaN) in L06 "
    "(calibration insert), where they read 0 or open.",
    "**Polarization in L06** is noise (empty cups, at most 0.8%).",
    "**Pump-stack state, gate valve, separator set point** are inferred by the sibling studies; the gate valve "
    "has no channel and is taken as open when the boosters are on.",
    "**Temperature setpoint** is inferred (no set point is logged); see the confidence breakdown. Below "
    f"{SCALE_MIN} K the ITS-90 He-4 scale is extrapolated (down to 1.0 K). In a dry fridge the pressure is "
    "not a bath temperature: check `obs__nose_lhe_pct` and `lbl__mode`.",
    "**TE periods** come from `fridge_twin/dataset/te_periods.csv`, checked against the logbook RAG: the "
    "sibling timeline's inferred windows were hours off on Jun 12, Jul 1 and Jul 2. The Jun 26 TE could not "
    "be placed (the timeline's window was a T1/hold at 100 Torr), so it is not marked.",
    "**Nose-probe staleness** (`lbl__nose_level_stale`) is inferred from exactly flat readings; the probe's "
    "CONT/HOLD mode is not recorded.",
    "**Microwaves on is production** (`lbl__microwaves_on`, from the splitter temperature): polarizing can "
    "start before the boosters come on (Jun 28 2024 19:04, ECL #5935), and those minutes are `production`, "
    "not hold. L06 has no splitter data (calibration insert) and is microwaves off: the shift forms log "
    "'Microwave frequency (MHz) 0 0' and magnet current 0 on 7-9 Jun (ECL #5448, #5461, #5473), and the 227 pol "
    "minutes (6-7 Jun) show EIP 0 and EIO at room temperature. L08 pol data end Jul 6 21:10: the last ~41 h are "
    "taken as microwaves off, unconfirmed. (The cryo `Microwave A/B` thermocouples do not respond to the microwaves.)",
    "**Saturated readings** (`lbl__sat_*`): a channel at its sensor's limit, where the true value is at or "
    "beyond it (nose probe at 100 % or at/below 0 %, Fridge/100, separator and magnet return pressure, MagRet "
    "bypass flow). Marked only; each twin decides how to treat them. Limits in `fridge_twin/dataset/saturation.py`.",
]

NOSE_PROBE = [
    "**Saturates at 100 % below Heat-Ex Bottom**: 'below the He.ex bottom (above nose 100%)' (ELOG #1113); "
    "'~8 hrs from the Heat Ex. Bottom to 100% level' (ECL #5683). It cannot show a fill rising to its target "
    "or an overfill: use Heat-Ex Bottom/Top and Ann-Plate Top above 100 %, as operators did (ECL #5886, #5863).",
    "**False 100 % while dry** (`lbl__nose_level_fault`): Jul 6 2024 08:10-08:40 and 10:10-19:49, Jul 7 "
    "14:10-15:10, with Cernox 7 at 44-77 K and Ann-Plate Top ~1030 ohm (data; not mentioned in the logs, "
    "operators watched Cernox, ECL #6156 #6157). Those minutes count as `dry` for the setpoint confidence.",
    "**Reads below zero when empty**, down to -5 %: 'Nose LHe level is -3%' (ECL #6181). Steps of ~0.37 %.",
    "**HOLD mode** updates about every 30 min (Jul 6-7 staircase: 04:42, 05:12, 05:42), CONT about every "
    "minute (Jun 17 fill). The mode is not recorded (the only logged nose-probe change is May 1, ECL #5124); "
    f"`lbl__nose_level_stale` marks flat runs >= {STALE_MIN_MINUTES} min between 0 and 100 %.",
    "**No calibration**: what height 0 % and 100 % are is not documented and no offset change is logged. In "
    "the Jun 17 fill Ann-Plate Top went cold when the probe read only 31-37 %.",
    "**Unverifiable**: L06 Jun 6 20:00 - Jun 9 22:00 reads ~100 % almost throughout; the calibration insert "
    "has no Cernox to cross-check it.",
]


def _per_load(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for load, g in d.groupby("ctx__load"):
        hours = (g.lbl__mode.value_counts() / 60).round(1)
        fills = g.drop_duplicates("lbl__fill_id").dropna(subset=["lbl__fill_id"]).lbl__fill_type.value_counts()
        te_on = g.phys__te_measurement.to_numpy(int)
        te = int(np.sum(np.diff(np.r_[0, te_on]) == 1))
        rows.append({"load": load, "split": g.lbl__split.iloc[0], "insert": g.ctx__insert.iloc[0],
                     "minutes": len(g), "start": f"{g.index[0]:%Y-%m-%d %H:%M}", "end": f"{g.index[-1]:%Y-%m-%d %H:%M}",
                     **{f"h_{m}": hours.get(m, 0.0) for m in MODES},
                     "h_in_episodes": round(g.lbl__episode_id.notna().sum() / 60, 1),
                     "episodes": g.lbl__episode_id.nunique(), "top_up": fills.get("top_up", 0),
                     "cold_fill": fills.get("cold_fill", 0), "boiloff_intervals": g.lbl__boiloff_id.nunique(),
                     "te_periods": int(te), "cernox7_%": round(100 * g.phys__cernox7_k.notna().mean(), 1)})
    return pd.DataFrame(rows)


def mode_minutes(d: pd.DataFrame) -> pd.DataFrame:
    """Minutes per `lbl__mode`, train and test as columns."""
    t = d.groupby("lbl__split").lbl__mode.value_counts().unstack(0, fill_value=0)
    return t.reindex(list(MODES), fill_value=0).rename_axis("mode").rename_axis(None, axis=1)


# Why a label fires only in the test load (L08). A new test-only label shows "no reason recorded" until added.
TEST_ONLY_REASONS = {
    "lbl__episode_type = boiloff": "the only boil-off with no hold fill around it is B04 (Jul 7, L08); L07's "
                                   "boil-offs sit inside hold episodes (hold+boiloff)",
    "lbl__excluded_reason = fragment": "L08 switches between hold and production often (27 production windows vs "
                                       "7 in train), leaving short stretches",
    "lbl__excluded_reason = no_pump_data": "the pump-stack study has no state for three short L08 windows",
    "lbl__excluded_reason = partial_fill": "only L08 has stretches opening or closing inside a fill (quench, "
                                           "production and gap edges)",
    "lbl__nose_level_stale": "the probe was in CONT throughout L06+L07; HOLD only in L08 (ADR-0005)",
    "lbl__nose_level_fault": "the false-full reading happened only Jul 6-7 2024 (L08) (ADR-0005)",
}


def label_counts(d: pd.DataFrame) -> pd.DataFrame:
    """How often each label fires per split: minutes, and events (distinct ids, or runs of a flag). Labels with a
    few values get one row per value. `test_only` marks a label that never fires in train."""
    rows = []
    for c in [c for c in d.columns if c.startswith("lbl__") and c not in ("lbl__split", "lbl__mode")]:
        s = d[c]
        if pd.api.types.is_bool_dtype(s):
            parts = {c: s}
        elif c.endswith("_id") or pd.api.types.is_numeric_dtype(s):
            parts = {c: s.notna()}
        else:
            parts = {f"{c} = {v}": s.eq(v) for v in sorted(s.dropna().unique())}
        for name, hit in parts.items():
            row = {"label": name}
            for split, g in hit.groupby(d.lbl__split):
                g = g.fillna(False).astype(bool)
                ev = d.loc[g.index[g], c].nunique() if c.endswith("_id") else int((np.diff(np.r_[0, g.to_numpy(int)]) == 1).sum())
                row[f"{split}_minutes"], row[f"{split}_events"] = int(g.sum()), int(ev)
            rows.append(row)
    t = pd.DataFrame(rows).fillna(0)
    for c in t.columns[1:]:
        t[c] = t[c].astype(int)
    if "train_minutes" in t and "test_minutes" in t:
        t["test_only"] = (t.train_minutes == 0) & (t.test_minutes > 0)
        t["why_test_only"] = [TEST_ONLY_REASONS.get(n, "no reason recorded") if o else ""
                              for n, o in zip(t.label, t.test_only)]
    order = ["label"] + [f"{s}_{k}" for s in ("train", "test") for k in ("minutes", "events")] + ["test_only", "why_test_only"]
    return t[[c for c in order if c in t]]


def _rag_status(asked: pd.DataFrame | None) -> list[str]:
    if asked is None or asked.empty:
        return []
    t = asked.assign(answer=[f"cached {a}" if a else "not yet consulted (run --ask-rag)" for a in asked.asked_at])
    return ["\nLogbook RAG questions behind this section and the set-point notes:\n",
            md_table(t[["case_id", "answer"]])]


def _label_params(label_params: dict | None) -> list[str]:
    """The #1 label parameters used for the build (detect.Params, EpisodeParams, LheParams)."""
    if not label_params:
        return []
    out = ["## Label parameters (#1)\n", "The labels in `lbl__` were built with:\n"]
    for name, prm in label_params.items():
        out.append(f"- `{type(prm).__name__}` ({name}): `{asdict(prm)}`")
    return out + [""]


def _missing(d: pd.DataFrame, columns: pd.DataFrame) -> pd.DataFrame:
    miss = d.isna().groupby(d.ctx__load).mean().T.mul(100).round(1)
    miss.columns = [f"{c} missing %" for c in miss.columns]
    meta = columns.set_index("name")[["group", "unit", "source"]]
    return meta.join(miss).reset_index().rename(columns={"index": "name"})


def write_card(frames: dict[str, pd.DataFrame], segments: pd.DataFrame, columns: pd.DataFrame, out: Path,
               argv, params, data_root: Path, label_params: dict | None = None,
               rag_asked: pd.DataFrame | None = None, review_path: Path | None = None) -> Path:
    d = pd.concat(frames.values()).sort_index()
    loads = _per_load(d)
    conf = (d.groupby("ctx__load").ctx__temp_setpoint_conf.value_counts(normalize=True).mul(100).round(1)
            .unstack(fill_value=0.0))
    split_counts = loads.groupby("split")[["minutes", "episodes", "top_up", "cold_fill", "boiloff_intervals",
                                           "te_periods"]].sum()
    seg_summary = (segments.groupby(["load", "mode", "confidence"]).n_minutes.agg(["count", "sum"])
                   .rename(columns={"count": "segments", "sum": "minutes"}))
    lines = [
        "# Episode dataset: data card\n",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m fridge_twin.dataset {' '.join(argv or [])}` "
        f"from `{data_root}` (read-only). Times are US Central on a 1-minute grid; every minute of each load "
        "is a row, gaps are NaN.\n",
        (f"Labels: #1 with the human review `{review_path}` applied (as `python -m fridge_twin.labels`).\n"
         if review_path is not None else
         "Labels: #1 detector labels, **no human review applied** (`--no-review`, or no review.csv found).\n"),
        "Split (fixed, never by time): **train** = L06 + L07, **test** = L08. Filter with `lbl__mode` and "
        "`lbl__episode_id`. Column groups: `act__` actions, `ctx__` replayed context, `der__` derived (never an observation), `obs__` candidate "
        "observations, `phys__` physics observables (not agent observations in phase 1), `lbl__` labels.\n",
        "## Loads\n", md_table(loads),
        "## Counts per split\n", md_table(split_counts),
        "Minutes per `lbl__mode` (first match wins: `excluded` = quench, atmosphere or data-gap window; then "
        "boiloff, production, pump_off, no_data, hold):\n", md_table(mode_minutes(d)),
        "Small samples: cold fills and boil-off intervals are rare; Cernox (target temperature) exists only "
        "with the production insert, so L07 is the only training load with it.\n",
        "## How often each label fires\n",
        "Minutes and events (distinct ids, or separate runs of a flag) per split. A label that fires only in test "
        "(`test_only`) cannot be checked on train; see ADR-0005 for the nose-probe flags.\n",
        md_table(label_counts(d)),
        "## Known bad and special channels\n", *[f"- {s}" for s in KNOWN_ISSUES], "",
        "## Nose level probe\n",
        "A rough level indicator between 0 and 100 %, and only with liquid in the fridge (checked against the "
        "logbook RAG: `python -m fridge_twin.dataset --ask-rag` asks the questions in "
        "`fridge_twin/dataset/rag_questions.csv` and caches the answers in `rag_answers.json` next to this card).\n",
        *[f"- {s}" for s in NOSE_PROBE],
        f"\nFlagged minutes: fault {int(d.lbl__nose_level_fault.sum())}, stale (HOLD) "
        f"{int(d.lbl__nose_level_stale.sum())}, reading exactly 100 % "
        f"{round(100 * d.obs__nose_lhe_pct.ge(99.95).mean(), 1)} % of all minutes.\n",
        *_rag_status(rag_asked),
        "## Temperature setpoint\n",
        "GV-bypass mode is inferred from its motion (PID = moving, manual = frozen); PID set points are "
        "fridge-pressure plateaus, converted to K with ITS-90 He-4. Confidence: `high` (PID, long, quiet), "
        "`medium` (PID, short or noisy), `low` (manual plateau), `carried` (fills, gaps, transitions: the "
        "last segment carried forward), `dry` (nose level <= 1 %: the pressure is not a bath temperature; value kept), `none` (no usable segment in the load). Ramps are listed in the segments "
        "as `transition` but never used. Spread is 1.4826 x MAD. Segments are in `setpoint_segments.csv`; plots in `plots/`.\n",
        "**Not causal.** The set point at minute t uses whole-segment medians, centred rolling windows and a "
        "backward fill, so it depends on pressure after t (the mode, on GV-bypass motion up to ~7 min after t). "
        f"{', '.join(f'`{c}`' for c in NON_CAUSAL)} are labels for analysis: do not feed them to a twin or a "
        "policy as observations or replayed context (#5). `columns.csv` flags them in `non_causal`; drop those "
        "columns before building any model input. The `ctx__temp_setpoint_*` names are kept for compatibility "
        "despite the `ctx__` prefix.\n",
        "Set points are rounded by `round_steps` (above Torr, step; first match): "
        + ", ".join(f"{step:g} Torr above {above:g} Torr" for above, step in params.round_steps) + ".\n",
        "Share of minutes by confidence (%):\n", md_table(conf),
        "Segments:\n", md_table(seg_summary),
        f"`SetpointParams`: `{params.as_dict()}`\n",
        *_label_params(label_params),
        "## Missing data\n",
        "Missing-data rate (% of load minutes) per column. Derived and label columns are NaN by design "
        "outside their intervals.\n",
        md_table(_missing(d, columns)),
    ]
    path = out / "data_card.md"
    path.write_text("\n".join(lines))
    return path


def _bands(ax, idx, mask, color, alpha):
    for a, b in true_runs(mask):
        ax.axvspan(idx[a], idx[b - 1], color=color, alpha=alpha, lw=0)


def write_plots(frames: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    pdir = out / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    paths = []
    d = pd.concat(frames.values()).sort_index()
    for load, g in d.groupby("ctx__load"):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 7), sharex=True, height_ratios=[3, 2])
        idx = g.index
        for mode, color in MODE_COLORS.items():
            _bands(ax1, idx, g.act__gvb_mode.eq(mode), color, 0.08)
        _bands(ax1, idx, g.phys__te_measurement, TE_COLOR, 0.25)
        p = fridge_pressure(g.obs__fridge_1000_torr, g.obs__fridge_100_torr)
        ax1.plot(idx, p, color=INK2, lw=0.6, label="fridge pressure")
        ax1.plot(idx, g.act__gvb_p_setpoint_torr, color=MODE_COLORS["pid"], lw=1.8, label="inferred PID set point")
        ax1.set_yscale("log")
        ax1.set_ylabel("Torr")
        handles = ax1.get_legend_handles_labels()[0] + [
            Patch(color=MODE_COLORS["pid"], alpha=0.3, label="GV bypass: PID"),
            Patch(color=MODE_COLORS["manual"], alpha=0.3, label="GV bypass: manual"),
            Patch(color=TE_COLOR, alpha=0.4, label="TE measurement (logbook)")]
        ax1.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=5)
        ax1.set_title(f"{load}: fridge pressure and inferred GV-bypass set point", loc="left", color=INK)
        ax2.plot(idx, g.der__fridge_t_k, color=INK2, lw=0.6, label="bath temperature (ITS-90 of pressure)")
        ax2.plot(idx, g.ctx__temp_setpoint_k, color=INK, lw=1.5, label="inferred temperature setpoint")
        ax2.set_ylabel("K")
        ax2.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
        for ax in (ax1, ax2):
            ax.grid(color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d", tz=idx.tz))
        fig.tight_layout()
        path = pdir / f"setpoint_{load}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths
