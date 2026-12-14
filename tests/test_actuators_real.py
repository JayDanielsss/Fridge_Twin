"""Actuator characterization on the real raw files and the real train split (read-only, outputs into tmp)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.actuators import speeds
from fridge_twin.util import CENTRAL

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "outputs" / "dataset" / "train.parquet"

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None

pytestmark = pytest.mark.skipif(ROOT is None or not TRAIN.exists(),
                                reason="Data_Analaysis store or outputs/dataset/train.parquet not available")


@pytest.fixture(scope="module")
def raw():
    return S.raw_cryo(ROOT, "fridge_valve", "2024-06-17", "2024-06-17 23:59")


def test_raw_minute_means_match_store(raw):
    train = pd.read_parquet(TRAIN, columns=["act__rv_pos_turns"])["act__rv_pos_turns"]
    day = train[(train.index >= pd.Timestamp("2024-06-17", tz=CENTRAL)) & (train.index < pd.Timestamp("2024-06-18", tz=CENTRAL))]
    mean = raw["RV Pot"].resample("1min").mean()
    both = pd.concat([mean, day], axis=1, join="inner").dropna()
    assert len(both) > 1000
    assert (both.iloc[:, 0] - both.iloc[:, 1]).abs().median() < 0.02
    moving = both.index[raw["RV Pot"].resample("1min").std().reindex(both.index) > 0.05]
    assert len(moving) >= 3                                             # the median alone is blind on a flat day
    assert (both.loc[moving].iloc[:, 0] - both.loc[moving].iloc[:, 1]).abs().median() < 0.1


def test_jun17_rv_opening_speed(raw):
    m = speeds.valve_moves(raw, "Run Valve", "RV Pot", valve="rv")
    day17 = m[(m.direction == "open") & (m.d_turns > 2.0)]
    assert len(day17) >= 1
    assert 0.05 <= day17.speed_turns_s.iloc[0] <= 0.12


# ------------------------------------------------------------------ interlocks (#26)

@pytest.fixture(scope="module")
def interlock_run(tmp_path_factory):
    """interlock_section on the real train data, into pytest's tmp dir; the files it opens are recorded."""
    from fridge_twin.actuators import Context, interlocks, train_windows
    opened, real_csv, real_pq = [], pd.read_csv, pd.read_parquet
    mp = pytest.MonkeyPatch()
    mp.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    out = tmp_path_factory.mktemp("act")
    ctx = Context(root=ROOT, dataset=TRAIN.parent, labels=REPO / "outputs" / "labels", out=out, windows=train_windows(ROOT))
    try:
        section = interlocks.interlock_section(ctx)
    finally:
        mp.undo()
    return ctx, section, pd.read_csv(out / "closes.csv", parse_dates=["t"]), opened


def test_interlocks_read_only_train(interlock_run):
    _, _, _, opened = interlock_run
    days = {p.split("/")[-2] for p in opened if "cryo_control" in p}
    assert days and max(days) <= "2024-06-21" and min(days) >= "2024-06-05"          # L06 and L07 days only
    assert not any(p.endswith("test.parquet") for p in opened)


def test_n022_found_by_name_with_about_ten_minutes(interlock_run):
    from fridge_twin.actuators import interlocks
    ctx, section, closes, _ = interlock_run
    cases = interlocks.named_cases(ctx.labels)
    assert set(cases.name) == {"N022", "N081"}
    rows = interlocks.case_rows(cases, closes.assign(t=closes.t.dt.tz_convert("America/Chicago")), ctx.windows).set_index("name")
    n022 = rows.loc["N022"]
    assert n022.status == "found" and n022.both_within_30s and not n022.operator_logged
    assert 600 <= n022.open_s <= 660
    assert "N022" in section.body and "N081" in section.body


def test_n081_is_l08_and_never_read(interlock_run):
    from fridge_twin.actuators import interlocks
    ctx, _, closes, _ = interlock_run
    n081 = interlocks.named_cases(ctx.labels).set_index("name").loc["N081"]
    assert n081.start.month == 7 and n081.start > max(b for _, b in ctx.windows)    # Jul 5 is in L08: the test split
    assert (closes.t.dt.tz_convert("America/Chicago") <= max(b for _, b in ctx.windows)).all()


def test_interlock_constants_are_complete(interlock_run):
    _, section, _, _ = interlock_run
    names = {c.name for c in section.constants}
    assert names == {"interlock_heatex_top_verdict", "interlock_heatex_top_default", "interlock_fill_timer_verdict",
                     "interlock_fill_timer_limit_min", "interlock_fill_timer_resets_on_command",
                     "interlock_fill_timer_default", "interlock_trip_position_turns"}
