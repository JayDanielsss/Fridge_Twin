"""Assemble the 1-minute episode dataset: one frame per load, then the fixed train/test split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..labels.detect import Params
from ..labels.pipeline import Labels
from ..labels.rag import RagCache
from ..util import in_intervals
from .card import write_card, write_plots
from .adapter import RAW_CHANNELS, ChannelSpec, Source, SpinQuest2024, _c
from ..labels.microwaves import microwaves_on
from .minute_labels import STALE_MIN_MINUTES, minute_labels, nose_fault, nose_stale
from .saturation import SATURATION, flag_column, saturated
from .setpoint import NON_CAUSAL, SetpointParams, infer, mark_dry

SPLITS = {"train": ("L06", "L07"), "test": ("L08",)}
RAG_QUESTIONS = Path(__file__).with_name("rag_questions.csv")   # set-point and nose-probe questions for the RAG


def rag_questions(path: Path = RAG_QUESTIONS) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)

DERIVED: list[ChannelSpec] = [
    _c("act__gvb_mode", "", "derived:setpoint", "GV bypass mode inferred from its motion: pid / manual / unknown"),
    _c("act__gvb_p_setpoint_torr", "Torr", "derived:setpoint", "inferred GV-bypass PID pressure set point (NaN unless pid)"),
    _c("act__sep_setpoint_slm", "slm", "study:Separator_study", "separator flow set point inferred from flow plateaus"),
    _c("ctx__pump_state", "", "study:Pump_Stack_Study", "pump stack: backing / boosters / off / no data"),
    _c("ctx__gate_valve_open", "bool", "derived:pump_state", "gate valve open, inferred from boosters on (no GV channel)"),
    _c("ctx__magnet_fill", "bool", "study:Valve_study", "magnet being filled from a QT dewar"),
    _c("ctx__load", "", "timeline:target_loads", "target load id"),
    _c("ctx__insert", "", "timeline:target_loads", "insert type (production / calibration)"),
    _c("ctx__top_cup", "", "timeline:target_loads", "top-cup material"),
    _c("ctx__temp_setpoint_k", "K", "derived:setpoint", "inferred temperature setpoint (ITS-90 of the pressure plateau)"),
    _c("ctx__temp_setpoint_conf", "", "derived:setpoint", "setpoint confidence: high / medium / low / carried / dry (nose <= 1 % or a false full reading) / none"),
    _c("ctx__temp_setpoint_suspended", "bool", "derived:labels", "minute inside a fill (setpoint suspended)"),
    _c("der__fridge_t_k", "K", "derived:its90", "nose bath temperature from fridge pressure via ITS-90 He-4"),
    _c("phys__te_measurement", "bool", "timeline:state_timeline", "fridge held for a TE measurement (logbook-confirmed list te_periods.csv, else timeline)"),
    _c("phys__te_confidence", "", "timeline:state_timeline", "TE window source: logbook (times in an entry) / data (window from data around a logged TE) / timeline confidence"),
    _c("lbl__split", "", "derived:split", "train (L06, L07) or test (L08)"),
    _c("lbl__mode", "", "labels:#1", "fridge mode, first match wins: excluded (quench, atm window, data gap) / boiloff / vapour_cooling / production (boosters or microwaves on) / pump_off / no_data / hold"),
    _c("lbl__episode_id", "", "labels:#1", "episode id"),
    _c("lbl__episode_type", "", "labels:#1", "episode type: hold / hold+boiloff / boiloff (a boil-off recovery)"),
    _c("lbl__fill_id", "", "labels:#1", "fill id"),
    _c("lbl__fill_type", "", "labels:#1", "top_up / cold_fill"),
    _c("lbl__fill_lhe_drawn_l", "L", "labels:#1", "operator LHe draw for the whole fill (on each of its minutes)"),
    _c("lbl__non_fill_kind", "", "labels:#1", "valve opening that was not a fill: blip / stall / feed / ..."),
    _c("lbl__boiloff_id", "", "labels:#1", "boil-off cooling interval id"),
    _c("lbl__excluded_reason", "", "labels:#1", "why the minute is outside an episode (#1 exclusions: production, quench, no_fill, atm_window, ...)"),
    _c("lbl__nose_level_stale", "bool", "derived:nose", f"nose level exactly flat >= {STALE_MIN_MINUTES} min mid-range (probe in HOLD, ~30 min updates; inferred)"),
    _c("lbl__nose_level_fault", "bool", "derived:nose", f"probe reads >= {Params().full_nose_pct:g} % while Ann-Plate Top reads dry (< {Params().nose_fault_ap_ohm:g} ohm): a false full reading"),
    _c("lbl__microwaves_on", "bool", "derived:splitter", "microwaves on, from the splitter temperature (labels.microwaves); microwaves on is production"),
    *[_c(flag_column(col, side), "bool", "derived:saturation",
         f"{col} saturated: {'at or above' if side == 'high' else 'at or below'} {limit:g}, true value at or beyond it")
      for col, limits in SATURATION.items() for side, limit in limits],
]


NON_CAUSAL_NOTE = "; NOT causal: uses data after t, a label only (never an observation or replayed context)"


def columns_table() -> pd.DataFrame:
    """One row per column; `non_causal` marks the columns whose value at t uses data after t (setpoint.NON_CAUSAL)."""
    return pd.DataFrame([dict(name=c.column, group=c.group, unit=c.unit, source=c.source,
                              description=c.description + (NON_CAUSAL_NOTE if c.column in NON_CAUSAL else ""),
                              non_causal=c.column in NON_CAUSAL) for c in RAW_CHANNELS + DERIVED])


def split_of(load_id: str) -> str:
    return next(k for k, v in SPLITS.items() if load_id in v)


def build_load(src: Source, load: pd.Series, lab: Labels, sp: SetpointParams = SetpointParams()
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = src.raw(load)
    idx = f.index
    pump = src.pump_states().reindex(idx).fillna("no data")
    microwaves = microwaves_on(f.phys__splitter_temp)
    lbl = minute_labels(idx, lab, pump, microwaves)
    per, segs = infer(f.obs__fridge_1000_torr, f.obs__fridge_100_torr, f.act__gvb_pos_turns,
                      pd.Series(lbl.lbl__fill_id.notna().to_numpy(), idx), sp)
    f = pd.concat([f, per], axis=1)
    fault = nose_fault(f.obs__nose_lhe_pct, f.obs__ann_plate_top_ohm)
    f["ctx__temp_setpoint_conf"] = mark_dry(f.ctx__temp_setpoint_conf, f.obs__nose_lhe_pct, fault=fault)
    f["act__sep_setpoint_slm"] = src.separator_setpoints().reindex(idx)
    f["ctx__pump_state"] = pump
    f["ctx__gate_valve_open"] = pump.eq("boosters")
    mf = src.magnet_fills()
    f["ctx__magnet_fill"] = in_intervals(idx, mf.start, mf.end)
    f["ctx__load"], f["ctx__insert"], f["ctx__top_cup"] = load.load_id, load.insert, load.top_cup
    te = src.te_periods()
    f["phys__te_measurement"] = in_intervals(idx, te.start, te.end)
    f["phys__te_confidence"] = pd.Series(None, idx, dtype=object)
    for r in te.itertuples():
        f.loc[in_intervals(idx, [r.start], [r.end]), "phys__te_confidence"] = r.confidence
    f["lbl__split"] = split_of(load.load_id)
    f = pd.concat([f, lbl], axis=1)
    f["lbl__nose_level_stale"] = nose_stale(f.obs__nose_lhe_pct)
    f["lbl__nose_level_fault"] = fault
    f["lbl__microwaves_on"] = microwaves
    f = pd.concat([f, saturated(f)], axis=1)
    segs.insert(0, "load", load.load_id)
    return f[columns_table().name.tolist()], segs


def build_dataset(root: Path, loads, out: Path, cache_dir: Path | None = None,
                  sp: SetpointParams = SetpointParams(), source: Source | None = None,
                  argv: list[str] | None = None, review: pd.DataFrame | None = None,
                  review_path: Path | None = None) -> dict[str, Path]:
    """`review`: the #1 label review (review.csv) applied after detection, as `python -m fridge_twin.labels` does;
    None gives the detector's raw labels. `review_path` is only recorded in the data card. Ignored with `source`."""
    src = source or SpinQuest2024(root, cache_dir, review)
    loads = list(loads)
    lab = src.labels(loads)
    frames, segs = {}, []
    for _, ld in src.loads(loads).iterrows():
        f, s = build_load(src, ld, lab, sp)
        frames.setdefault(split_of(ld.load_id), []).append(f)
        segs.append(s)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in SPLITS:
        (out / f"{split}.parquet").unlink(missing_ok=True)
        if split in frames:
            paths[split] = out / f"{split}.parquet"
            pd.concat(frames[split]).sort_index().to_parquet(paths[split])
    paths["columns"] = out / "columns.csv"
    columns_table().to_csv(paths["columns"], index=False)
    paths["segments"] = out / "setpoint_segments.csv"
    segments = pd.concat(segs, ignore_index=True)
    segments.to_csv(paths["segments"], index=False)
    merged = {k: pd.concat(v).sort_index() for k, v in frames.items()}
    rag = RagCache(out / "rag_answers.json")
    asked = rag_questions().assign(asked_at=lambda q: [(rag.get(c, t) or {}).get("asked_at", "")
                                                       for c, t in zip(q.case_id, q.question)])
    paths["card"] = write_card(merged, segments, columns_table(), out, argv, sp, root, label_params=lab.params,
                               rag_asked=asked, review_path=review_path if review is not None else None)
    paths["plots"] = write_plots(merged, out)[0].parent
    return paths
