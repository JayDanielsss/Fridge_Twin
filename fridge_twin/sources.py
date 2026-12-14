"""Read-only access to the sibling `Data_Analaysis` project.

Nothing here writes to that project. Times are returned in US Central (the clock the logbooks and
the sibling's tables use), as tz-aware timestamps.

- `minute_frame`: wide 1-minute table of the fill channels, from `Data/_store/bins/cryo/*.parquet`
  (long format: channel, t [UTC], mean, min, max, n).
- `target_loads`, `pump_states`, `separator_setpoints`, `magnet_fills`: tables made by the sibling's
  timeline and studies.
- `raw_cryo`: the ~1.6 s raw `record.tsv` files of `Data/cryo_control/<subsystem>/<day>/`.
- `logbook_entries`: both logbooks, exported through the sibling's own venv and loader.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .util import CENTRAL  # noqa: F401  (re-exported: callers use S.CENTRAL)
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1].parent / "Data_Analaysis"

# store channel id -> short column name used throughout fridge_twin
FILL_CHANNELS = {
    "fridge_valve/record:Nose LHe Level": "nose",
    "fridge_valve/record:RV Pot": "rv",
    "fridge_valve/record:BV Pot": "bv",
    "fridge_valve/record:Run Valve": "rv_cmd",
    "fridge_valve/record:Bypass Valve": "bv_cmd",
    "MagnetPS/level:Magnet LHe Liter": "mag_l",
    "MagnetPS/level:Magnet LHe Level": "mag_pct",
    "lakeshore218/01:Heat-Ex Top": "hx_top",
    "lakeshore218/01:Heat-Ex Bottom": "hx_bot",
    "lakeshore218/01:Ann-Plate Top": "ap_top",
    "thcd400/record:Separator Return": "sep_flow",
    "MagRetBypass/record:MagRetBypass Opening": "magret",
    "GVBypass/record:GVBypass Opening": "gvb",
    "mks670/p1000:Fridge/1000": "p_fridge",
    "mks670/p0100:Fridge/100": "p100",
}


def data_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("FRIDGE_TWIN_DATA") or DEFAULT_DATA_ROOT)
    if not (root / "Data" / "_store").exists():
        raise FileNotFoundError(
            f"No Data_Analaysis store under {root}. Pass --data-root or set FRIDGE_TWIN_DATA.")
    return root


def central(ts) -> pd.Timestamp:
    """Parse a naive Central time string (or pass through a tz-aware timestamp)."""
    t = pd.Timestamp(ts)
    return t.tz_localize(CENTRAL) if t.tzinfo is None else t.tz_convert(CENTRAL)


def _months(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start.tz_convert("UTC").tz_localize(None),
                                                         end.tz_convert("UTC").tz_localize(None),
                                                         freq="M")]


# microwave on/off signal (labels.microwaves); store sub-folder "pol"
SPLITTER_CHANNEL = "pol/Splitter Temperature"


def splitter_temp(root: Path, start, end) -> pd.Series:
    """1-minute microwave splitter temperature (C); all NaN where the pol store has no data."""
    return minute_frame(root, start, end, {SPLITTER_CHANNEL: "splitter"}, kind="pol", missing_ok=True)["splitter"]


def minute_frame(root: Path, start, end, channels: dict[str, str] = FILL_CHANNELS, kind: str = "cryo",
                 missing_ok: bool = False) -> pd.DataFrame:
    """Wide 1-minute frame (Central index, every minute present; gaps are NaN).

    `kind` is the store sub-folder (`cryo`, `pol`, ...). With `missing_ok`, a range with no store
    files gives an all-NaN frame instead of an error."""
    start, end = central(start), central(end)
    full = pd.date_range(start.floor("min"), end.floor("min"), freq="1min", name="t")
    frames = []
    for month in _months(start, end):
        path = root / "Data" / "_store" / "bins" / kind / f"{month}.parquet"
        if path.exists():
            frames.append(pq.read_table(path, columns=["channel", "t", "mean"],
                                        filters=[("channel", "in", list(channels))]).to_pandas())
    if not frames:
        if missing_ok:
            return pd.DataFrame(float("nan"), index=full, columns=list(dict.fromkeys(channels.values())))
        raise FileNotFoundError(f"No {kind} store bins between {start} and {end}")
    long = pd.concat(frames, ignore_index=True)
    long["channel"] = long["channel"].astype(str).map(channels)
    wide = long.pivot_table(index="t", columns="channel", values="mean", aggfunc="mean")
    wide.index = wide.index.tz_convert(CENTRAL)
    wide = wide.reindex(full)
    for col in channels.values():
        if col not in wide:
            wide[col] = float("nan")
    wide.index.name = "t"
    return wide[list(dict.fromkeys(channels.values()))]


LABVIEW_EPOCH_OFFSET = 2_082_844_800        # seconds from 1904-01-01 (LabVIEW) to 1970-01-01 (Unix), both UTC


def _raw_names(root: Path, subsystem: str) -> list[str]:
    """Parameter names of `<subsystem>/record.tsv`, from `cryo_cont_parameter_list.tsv`."""
    for line in (root / "Data" / "cryo_control" / "cryo_cont_parameter_list.tsv").read_text().splitlines():
        f = line.split("\t")
        if f[0] == subsystem and f[1] == "record.tsv":
            return f[3:3 + int(f[2])]
    raise KeyError(f"{subsystem}/record.tsv is not in cryo_cont_parameter_list.tsv")


def raw_cryo(root: Path, subsystem: str, start, end, columns: list[str] | None = None) -> pd.DataFrame:
    """Raw ~1.6 s samples of `Data/cryo_control/<subsystem>/<day>/record.tsv`.

    Opens only the day folders (named by Central date) that touch [start, end]; whole days are returned,
    not trimmed to the window. Columns are named from the parameter list (all, or `columns`). The index is
    tz-aware Central, sorted, duplicate times dropped: column 0 of the file is LabVIEW seconds (1904 epoch, UTC).
    Days with no file are skipped; if none exists, FileNotFoundError."""
    start, end = central(start), central(end)
    names = _raw_names(root, subsystem)
    frames = []
    for day in pd.date_range(start.tz_localize(None).normalize(), end.tz_localize(None).normalize(), freq="D"):
        path = root / "Data" / "cryo_control" / subsystem / day.strftime("%Y-%m-%d") / "record.tsv"
        if path.exists():
            frames.append(pd.read_csv(path, sep="\t", header=None, names=["t", *names]))
    if not frames:
        raise FileNotFoundError(f"No raw {subsystem} days between {start} and {end}")
    df = pd.concat(frames, ignore_index=True)
    unix = df.pop("t") - LABVIEW_EPOCH_OFFSET
    df.index = pd.DatetimeIndex(pd.to_datetime(unix, unit="s", utc=True)).tz_convert(CENTRAL).rename("t")
    df = df[~df.index.duplicated()].sort_index()
    return df if columns is None else df[columns]


def _central_col(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.tz_localize(CENTRAL, ambiguous="NaT", nonexistent="NaT")


def target_loads(root: Path, loads: list[str], extra: tuple[str, ...] = ("insert", "top_cup")) -> pd.DataFrame:
    df = pd.read_csv(root / "timeline" / "target_loads.csv", usecols=["load_id", "start", "end", *extra])
    df = df[df.load_id.isin(loads)].copy()
    df["start"], df["end"] = _central_col(df.start), _central_col(df.end)
    return df.reset_index(drop=True)


def pump_states(root: Path) -> pd.Series:
    """Per-minute pump-stack state (backing / boosters / off / no data), Central index."""
    df = pd.read_csv(root / "Analysis" / "Pump_Stack_Study" / "output" / "pump_state_minutes.csv",
                     usecols=["time_central", "state"])
    df.index = _central_col(df.pop("time_central"))
    return df["state"][~df.index.duplicated()]


def separator_setpoints(root: Path) -> pd.Series:
    """Per-minute inferred separator set point (slm), Central index."""
    df = pd.read_csv(root / "Analysis" / "Separator_study" / "output" / "separator_setpoint_minutes.csv",
                     usecols=["time_central", "setpoint_slm"])
    df.index = _central_col(df.pop("time_central"))
    return df["setpoint_slm"][~df.index.duplicated()]


def magnet_fills(root: Path) -> pd.DataFrame:
    """Magnet fills from the QT dewars (Valve_study): fill_id, start, end, logbook_entries."""
    df = pd.read_csv(root / "Analysis" / "Valve_study" / "output" / "qt_fills.csv",
                     usecols=["fill_id", "start", "end", "logbook_entries"])
    df["start"], df["end"] = _central_col(df.start), _central_col(df.end)
    return df


def te_periods(root: Path) -> pd.DataFrame:
    """TE (thermal-equilibrium) measurement periods from the sibling's logbook timeline:
    start, end (Central), confidence (stated/inferred), evidence."""
    df = pd.read_csv(root / "timeline" / "state_timeline.csv")
    df = df[(df.field == "pol_state") & (df.value == "te_measurement")]
    out = pd.DataFrame({c: _central_col(df[f"{c}_central"].str.replace(r" C[DS]T$", "", regex=True))
                        for c in ("start", "end")})
    out["confidence"], out["evidence"] = df.confidence.values, df.evidence.values
    return out.dropna(subset=["start", "end"]).sort_values("start").reset_index(drop=True)


_EXPORT = r"""
import json, sys
from elog_rag.loader import load_entries
from elog_rag.times import CENTRAL
out = [dict(id=e.id, log=e.log, date=e.date.astimezone(CENTRAL).strftime('%Y-%m-%d %H:%M'),
            author=e.author, category=e.category, subject=e.subject, text=e.text,
            truncated=e.truncated) for e in load_entries()]
json.dump(out, sys.stdout)
"""


def logbook_entries(root: Path, cache: Path | None = None) -> pd.DataFrame:
    """ELOG + ECL entries (id, log, date [Central], author, category, subject, text, truncated).

    Uses the sibling's own venv and loader (read-only), so this project does not depend on its
    packages. With `cache`, the export is stored there and reused."""
    if cache is not None and cache.exists():
        rows = json.loads(cache.read_text())
    else:
        py = root / ".venv" / "bin" / "python"
        res = subprocess.run([str(py), "-c", _EXPORT], cwd=root, capture_output=True, text=True,
                             check=True)
        rows = json.loads(res.stdout)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows))
    df = pd.DataFrame(rows)
    df["date"] = _central_col(df.date)
    return df
