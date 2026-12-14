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


# ------------------------------------------------------------------ events, lag matrix, milestones (#27)

@pytest.fixture(scope="module")
def lag_run(tmp_path_factory):
    """lag_section on the real train data, into pytest's tmp dir; the files it opens are recorded."""
    from fridge_twin.actuators import Context, lags, train_windows
    opened, real_csv, real_pq = [], pd.read_csv, pd.read_parquet
    mp = pytest.MonkeyPatch()
    mp.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    out = tmp_path_factory.mktemp("lags")
    ctx = Context(root=ROOT, dataset=TRAIN.parent, labels=REPO / "outputs" / "labels", out=out, windows=train_windows(ROOT))
    if not (REPO / "outputs" / "obs_select" / "selection.csv").exists() or not (ctx.labels / "fills.csv").exists():
        mp.undo()
        pytest.skip("outputs/obs_select/selection.csv or outputs/labels/fills.csv not available")
    try:
        section = lags.lag_section(ctx)
    finally:
        mp.undo()
    return ctx, section, opened


def test_matrix_reads_only_train(lag_run):
    ctx, _, opened = lag_run
    assert not any(p.endswith("test.parquet") for p in opened)
    assert any(p.endswith("train.parquet") for p in opened)
    train = pd.read_parquet(TRAIN, columns=["lbl__split"])
    assert (train.lbl__split == "train").all()
    ev = pd.read_csv(ctx.out / "events.csv", parse_dates=["t"])
    assert (pd.to_datetime(ev.t, utc=True) <= pd.Timestamp("2024-06-21 12:00", tz=CENTRAL)).all()      # L07 ends Jun 21


def test_matrix_has_four_rows_per_kept_observation(lag_run):
    ctx, _, _ = lag_run
    sel = pd.read_csv(REPO / "outputs" / "obs_select" / "selection.csv")
    n_obs = int((sel.kept.astype(bool) & ~sel.channel.str.startswith("act__")).sum())
    m = pd.read_csv(ctx.out / "lag_matrix.csv")
    assert len(m) == 4 * n_obs and set(m.action) == {"rv", "bv", "gvb", "sep"} and m.observation.nunique() == n_obs
    assert (ctx.out / "plots" / "lag_matrix.png").exists()


def test_rv_ann_plate_top_dead_time_is_finite_for_top_ups(lag_run):
    from fridge_twin.actuators import lags
    ctx, _, _ = lag_run
    m = pd.read_csv(ctx.out / "lag_matrix.csv").set_index(["action", "observation"])
    cell = m.loc[("rv", "obs__ann_plate_top_ohm")]
    assert cell.n >= 3 and np.isfinite(cell.dead_median) and cell.status == "response"
    assert set(m.status) <= {"response", "no_response", "not_enough_data"}
    assert (m.loc[m.n < 3, "status"] == "not_enough_data").all() and (m.loc[m.n >= 3, "status"] != "not_enough_data").all()
    assert (m.loc["bv", "status"] == "not_enough_data").all()                  # every bypass event overlaps another action
    ev = pd.read_csv(ctx.out / "events.csv")
    fills = pd.read_csv(REPO / "outputs" / "labels" / "fills.csv").set_index("fill_id")
    top_ups = ev[(ev.action == "rv") & ev.kept & (ev.direction == "open") & (ev.source.map(fills.type) == "top_up")]
    assert len(top_ups) >= 3


def test_every_dropped_event_has_a_reason(lag_run):
    ctx, _, _ = lag_run
    ev = pd.read_csv(ctx.out / "events.csv", keep_default_na=False)
    assert ((ev.kept == False) == (ev.drop_reason != "")).all() and len(ev) > ev.kept.sum() > 0  # noqa: E712


def test_milestones_cover_train_fills_only(lag_run):
    ctx, section, _ = lag_run
    ms = pd.read_csv(ctx.out / "milestones.csv")
    fills = pd.read_csv(REPO / "outputs" / "labels" / "fills.csv")
    assert set(ms.fill_id) == set(fills[fills.load.isin(["L06", "L07"])].fill_id)
    assert ms.heatex_bottom_min[ms.type == "cold_fill"].isna().all() and ms.heatex_top_min[ms.type == "top_up"].isna().all()
    assert [c.name for c in section.constants] == ["obs_history_min"]
    assert section.constants[0].status == "measured" and section.constants[0].value > 0
    assert (ms.loc[ms.ap_top_already, "ap_top_min"].isna()).all()                # already wet: blank, never 0
    assert not (ms[[c for c in ms if c.endswith("_min")]] == 0).any().any()


# ------------------------------------------------------------------ GV-bypass PID (#28)

def test_pid_section_reads_only_train_and_writes_outputs(tmp_path):
    from fridge_twin.actuators import Context, pid, train_windows
    seg_path = TRAIN.parent / "setpoint_segments.csv"
    if not seg_path.exists():
        pytest.skip("outputs/dataset/setpoint_segments.csv not available")
    opened, real_csv, real_pq = [], pd.read_csv, pd.read_parquet
    mp = pytest.MonkeyPatch()
    mp.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    ctx = Context(root=ROOT, dataset=TRAIN.parent, labels=REPO / "outputs" / "labels", out=tmp_path, windows=train_windows(ROOT))
    try:
        section = pid.pid_section(ctx)
    finally:
        mp.undo()
    assert not any(p.endswith("test.parquet") for p in opened)
    steps = pd.read_csv(tmp_path / "pid_steps.csv", parse_dates=["t"])
    assert list(steps.columns) == pid.STEP_COLS and (tmp_path / "plots" / "pid_steps.png").exists()
    assert (pd.to_datetime(steps.t, utc=True) <= pd.Timestamp("2024-06-21 12:00", tz=CENTRAL)).all()      # L07 ends Jun 21
    assert {c.name for c in section.constants} >= set(pid.NAMES)
    assert section.title == "PID: ideal tracker and its gap"


# ------------------------------------------------------------------ separator priming (#29)

def test_priming_section_reads_only_train_and_writes_outputs(tmp_path):
    from fridge_twin.actuators import Context, priming, train_windows
    labels = REPO / "outputs" / "labels"
    if not (labels / "fills.csv").exists():
        pytest.skip("outputs/labels/fills.csv not available")
    opened, real_csv, real_pq = [], pd.read_csv, pd.read_parquet
    mp = pytest.MonkeyPatch()
    mp.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    ctx = Context(root=ROOT, dataset=TRAIN.parent, labels=labels, out=tmp_path, windows=train_windows(ROOT))
    try:
        section = priming.priming_section(ctx)
    finally:
        mp.undo()
    assert not any(p.endswith("test.parquet") for p in opened)
    tab = pd.read_csv(tmp_path / "priming.csv")
    assert list(tab.columns) == priming.COLUMNS and (tmp_path / "plots" / "priming.png").exists()
    fills = pd.read_csv(labels / "fills.csv")
    assert set(tab.fill_id) <= set(fills[fills["load"].isin(["L06", "L07"])].fill_id)     # no L08 fill
    assert {"prime_minutes_top_up", "prime_minutes_cold_fill"} <= {c.name for c in section.constants}


# ------------------------------------------------------------------ the full run (#30)

SPEC_ROWS = ["rv_speed_open", "rv_speed_close", "bv_speed_open", "bv_speed_close", "gvb_speed_max", "valve_cmd_delay",
             "interlock_heatex_top_verdict", "interlock_heatex_top_default", "interlock_fill_timer_verdict",
             "interlock_fill_timer_limit_min", "interlock_fill_timer_resets_on_command", "interlock_fill_timer_default",
             "interlock_trip_position_turns", "pid_rise_time_min", "pid_settling_time_min", "gvb_min_turns", "gvb_max_turns",
             "prime_minutes_top_up", "prime_minutes_cold_fill", "priming_required", "gvb_speed_p95", "obs_history_min"]
FILES = ["constants.csv", "valve_moves.csv", "closes.csv", "events.csv", "lag_matrix.csv", "milestones.csv",
         "pid_steps.csv", "priming.csv", "report.md"]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    from fridge_twin.actuators.__main__ import main
    out = tmp_path_factory.mktemp("full")
    opened, real_csv, real_pq = [], pd.read_csv, pd.read_parquet
    mp = pytest.MonkeyPatch()
    mp.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    mp.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    try:
        assert main(["--out", str(out)]) == 0
    finally:
        mp.undo()
    return out, opened


def test_cli_writes_every_output(full_run):
    out, _ = full_run
    for f in FILES:
        assert (out / f).stat().st_size > 0, f
    assert list((out / "plots").glob("*.png"))


def test_cli_reads_only_train(full_run):
    _, opened = full_run
    assert not any(p.endswith("test.parquet") for p in opened)
    days = {p.split("/")[-2] for p in opened if "cryo_control" in p}
    assert days and min(days) >= "2024-06-05" and max(days) <= "2024-06-21"                  # L06 and L07 days only


def test_constants_have_every_spec_row_and_no_thin_measurement(full_run):
    out, _ = full_run
    c = pd.read_csv(out / "constants.csv")
    assert list(c.columns) == ["name", "value", "unit", "n_events", "spread", "method", "status"]
    assert set(SPEC_ROWS) <= set(c.name)                                   # extra rows (gvb_speed_median, ...) are allowed
    assert c.name.is_unique
    assert not ((c.status == "measured") & (c.n_events < 3)).any()
    assert not c.name.str.startswith("prime_fills").any()                  # counts are report-only
    assert set(c.unit.fillna("")) <= {"", "turns", "turns/s", "s", "min"}
    from fridge_twin.actuators.constants import read_constants
    got = read_constants(out / "constants.csv")                            # a validating reader: types follow the status
    assert set(got) == set(c.name)
    for r in c.itertuples():
        want = {"measured": float, "assumed": float, "procedure_fallback": float, "not_enough_data": type(None), "verdict": str, "default": str}[r.status]
        assert isinstance(got[r.name], want), r.name


def test_priming_outcomes_and_report_summary(full_run):
    out, _ = full_run
    assert set(pd.read_csv(out / "priming.csv").outcome) <= {"filled", "not_reached"}
    text = (out / "report.md").read_text()
    assert text.index("## Summary") < text.index("For Jay to confirm")
    assert "interlock_fill_timer_verdict" in text.split("For Jay to confirm")[1].split("\n## ")[0]
