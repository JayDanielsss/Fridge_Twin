"""Actuator characterization (#31): raw reader, valve speeds, constants.csv. Synthetic, no real data."""

import numpy as np
import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.actuators import TRAIN_LOADS, speeds, train_windows
from fridge_twin.actuators import __main__ as cli
from fridge_twin.actuators.constants import COLUMNS, STATUSES, Constant, write_constants
from fridge_twin.util import CENTRAL

PARAMS = ("#directory_name\tfile_name\tnumber_of_parameters\tparameter_names\tparameter_units\n"
          "fridge_valve\trecord.tsv\t5\tNose LHe Level\tRun Valve\tBypass Valve\tRV Pot\tBV Pot\t%\tturn\tturn\tturn\tturn\n"
          "GVBypass\trecord.tsv\t1\tGVBypass Opening\tturn\n")
VALVE_COLS = ["Nose LHe Level", "Run Valve", "Bypass Valve", "RV Pot", "BV Pot"]
LABVIEW = S.LABVIEW_EPOCH_OFFSET


def write_day(root, subsystem, day, rows):
    """rows: [(central 'YYYY-MM-DD HH:MM:SS', values...)] written as LabVIEW seconds + values."""
    d = root / "Data" / "cryo_control" / subsystem / day
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for ts, *vals in rows:
        unix = pd.Timestamp(ts).tz_localize(CENTRAL).timestamp()
        lines.append("\t".join([f"{unix + LABVIEW:.2f}", *(f"{v:.3f}" for v in vals)]))
    (d / "record.tsv").write_text("\n".join(lines) + "\n")


def fake_root(tmp_path, with_store=False):
    (tmp_path / "Data" / "cryo_control").mkdir(parents=True)
    (tmp_path / "Data" / "cryo_control" / "cryo_cont_parameter_list.tsv").write_text(PARAMS)
    if with_store:
        (tmp_path / "Data" / "_store").mkdir()
    return tmp_path


# ------------------------------------------------------------------ raw reader

def test_raw_cryo_epoch_and_columns(tmp_path):
    root = fake_root(tmp_path)
    write_day(root, "fridge_valve", "2024-06-17",
              [("2024-06-17 01:23:07", 30.0, 0.1, 0.0, 0.13, -0.005),
               ("2024-06-17 01:23:08", 30.0, 0.2, 0.0, 0.25, -0.005),
               ("2024-06-17 01:23:08", 99.0, 9.9, 9.9, 9.9, 9.9)])           # duplicate time, dropped
    df = S.raw_cryo(root, "fridge_valve", "2024-06-17 00:00", "2024-06-17 23:00")
    assert list(df.columns) == VALVE_COLS
    assert str(df.index.tz) == CENTRAL
    assert df.index[0] == pd.Timestamp("2024-06-17 01:23:07", tz=CENTRAL)
    assert len(df) == 2 and df["RV Pot"].iloc[1] == pytest.approx(0.25)
    assert S.raw_cryo(root, "fridge_valve", "2024-06-17", "2024-06-17", columns=["RV Pot"]).columns.tolist() == ["RV Pot"]


def test_raw_cryo_only_requested_days(tmp_path, monkeypatch):
    root = fake_root(tmp_path)
    for day in ("2024-06-16", "2024-06-17", "2024-06-18", "2024-06-19"):
        write_day(root, "fridge_valve", day, [(f"{day} 12:00:00", 1, 0, 0, 0, 0)])
    opened = []
    real = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1])
    df = S.raw_cryo(root, "fridge_valve", "2024-06-17 20:00", "2024-06-18 03:00")
    assert [p.split("/")[-2] for p in opened] == ["2024-06-17", "2024-06-18"]
    assert len(df) == 2
    with pytest.raises(FileNotFoundError):
        S.raw_cryo(root, "fridge_valve", "2024-07-01", "2024-07-02")


def test_context_raw_keeps_only_rows_inside_the_windows(tmp_path):
    from fridge_twin.actuators import Context
    root = fake_root(tmp_path)
    rows = [(f"2024-06-17 {h:02d}:30:00", 1, 0, 0, 0, 0) for h in (1, 5, 9, 12, 15, 20)]
    write_day(root, "fridge_valve", "2024-06-17", rows)
    win = [(pd.Timestamp("2024-06-17 04:00", tz=CENTRAL), pd.Timestamp("2024-06-17 10:00", tz=CENTRAL)),
           (pd.Timestamp("2024-06-17 14:00", tz=CENTRAL), pd.Timestamp("2024-06-17 16:00", tz=CENTRAL))]
    ctx = Context(root=root, dataset=tmp_path, labels=tmp_path, out=tmp_path, windows=win)
    got = ctx.raw("fridge_valve")
    assert [t.hour for t in got.index] == [5, 9, 15]          # 01:30, 12:30 and 20:30 lie outside both windows


# ------------------------------------------------------------------ valve speeds

def synthetic_valve(speed=0.075, step=(0.0, 3.0), delay=4.0, seed=0, t_cmd=60.0, dt=1.6, total=240.0):
    """A command that steps at t_cmd; the pot starts moving `delay` s later at `speed` turns/s, ±0.005 noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, total, dt)
    cmd = np.where(t < t_cmd, step[0], step[1])
    sign = np.sign(step[1] - step[0])
    moved = np.clip((t - t_cmd - delay) * speed, 0, abs(step[1] - step[0]))
    pot = step[0] + sign * moved + rng.uniform(-0.005, 0.005, len(t))
    idx = pd.Timestamp("2024-06-17 01:00", tz=CENTRAL) + pd.to_timedelta(t, unit="s")
    return pd.DataFrame({"Run Valve": cmd, "RV Pot": pot}, index=idx)


def test_valve_move_speed_synthetic():
    raw = synthetic_valve()
    m = speeds.valve_moves(raw, "Run Valve", "RV Pot", valve="rv")
    assert len(m) == 1 and m.direction.iloc[0] == "open" and m.valve.iloc[0] == "rv"
    assert m.speed_turns_s.iloc[0] == pytest.approx(0.075, rel=0.05)
    assert m.delay_s.iloc[0] == pytest.approx(4.0, abs=2.0)          # first samples past the noise floor
    assert m.d_turns.iloc[0] == pytest.approx(3.0, abs=0.05)
    assert abs((m.t_cmd.iloc[0] - pd.Timestamp("2024-06-17 01:01:00", tz=CENTRAL)).total_seconds()) < 2


def test_pot_noise_not_a_move():
    raw = synthetic_valve(step=(0.0, 0.0))
    assert speeds.valve_moves(raw, "Run Valve", "RV Pot").empty
    small = synthetic_valve(step=(0.0, 0.1))                          # a 0.1 turn step is below min_step
    assert speeds.valve_moves(small, "Run Valve", "RV Pot").empty


def test_open_close_separate():
    op = synthetic_valve(speed=0.08, step=(0.0, 3.0))
    cl = synthetic_valve(speed=0.04, step=(3.0, 0.0), seed=1)
    cl.index = cl.index + pd.Timedelta(hours=1)
    m = speeds.valve_moves(pd.concat([op, cl]), "Run Valve", "RV Pot", valve="rv")
    assert list(m.direction) == ["open", "close"]
    assert m.speed_turns_s.iloc[0] == pytest.approx(0.08, rel=0.05)
    assert m.speed_turns_s.iloc[1] == pytest.approx(0.04, rel=0.05)
    rows = {c.name: c for c in speeds.speed_constants(pd.concat([m] * 3), pd.DataFrame())}
    assert rows["rv_speed_open"].value != pytest.approx(rows["rv_speed_close"].value, rel=0.2)


def moves_frame(valve, direction, speeds_, delay=1.0):
    return pd.DataFrame({"valve": valve, "direction": direction, "delay_s": delay,
                         "speed_turns_s": speeds_, "d_turns": 3.0,
                         "t_cmd": pd.date_range("2024-06-17", periods=len(speeds_), freq="1h", tz=CENTRAL)})


def test_single_speed_when_close():
    mv = pd.concat([moves_frame("rv", "open", [0.080, 0.082, 0.078]),
                    moves_frame("rv", "close", [0.075, 0.074, 0.076])])
    rows = {c.name: c for c in speeds.speed_constants(mv, pd.DataFrame())}
    assert rows["rv_speed_open"].value == rows["rv_speed_close"].value == pytest.approx(0.0765, abs=1e-3)
    assert "single speed" in rows["rv_speed_open"].method
    assert rows["rv_speed_open"].status == "measured" and rows["rv_speed_open"].n_events == 3
    assert rows["bv_speed_open"].status == "not_enough_data" and np.isnan(rows["bv_speed_open"].value)
    assert {"gvb_speed_max", "valve_cmd_delay"} <= set(rows)
    assert rows["valve_cmd_delay"].value == pytest.approx(1.0)


def test_gvb_move_slope():
    t = np.arange(0, 200, 1.6)
    g = np.full(len(t), 0.02)
    up = (t >= 50) & (t < 80)
    g[up] = 0.02 + (t[up] - 50) * 0.01                                # 0.01 turn/s for 30 s
    g[t >= 80] = 0.02 + 0.3
    g += np.random.default_rng(0).integers(-1, 2, len(t)) * 0.001     # +/-0.001 quantisation dither
    raw = pd.DataFrame({"GVBypass Opening": g}, index=pd.Timestamp("2024-06-17 01:00", tz=CENTRAL)
                       + pd.to_timedelta(t, unit="s"))
    m = speeds.gvb_moves(raw)
    assert len(m) == 1 and m.d_turns.iloc[0] == pytest.approx(0.30, abs=0.02)
    assert m.speed_turns_s.iloc[0] == pytest.approx(0.01, rel=0.15)
    assert speeds.gvb_moves(raw.assign(**{"GVBypass Opening": 0.02})).empty    # a flat opening has no move


def gvb_runs(speeds_, dur, nose):
    t0 = pd.Timestamp("2024-06-17 01:00", tz=CENTRAL)
    n = len(speeds_)
    start = t0 + pd.to_timedelta(np.arange(n) * 100, unit="s")
    dur = np.broadcast_to(np.asarray(dur, float), n)
    return pd.DataFrame({"t_start": start, "t_end": start + pd.to_timedelta(dur, unit="s"),
                         "d_turns": np.asarray(speeds_) * dur, "speed_turns_s": speeds_,
                         "nose_pct": np.broadcast_to(np.asarray(nose, float), n)})


def test_gvb_speed_p95_is_of_long_runs_outside_dry_fridge():
    sp = list(np.linspace(0.010, 0.030, 40)) + [0.5] * 5 + [0.4] * 5     # 40 good runs, 5 too short, 5 in a dry fridge
    dur = [20.0] * 40 + [1.6] * 5 + [20.0] * 5
    nose = [60.0] * 40 + [60.0] * 5 + [0.2] * 5
    rows = {c.name: c for c in speeds.speed_constants(pd.DataFrame(columns=speeds.MOVE_COLUMNS), gvb_runs(sp, dur, nose))}
    p95, med = rows["gvb_speed_p95"], rows["gvb_speed_median"]
    assert p95.value == pytest.approx(np.quantile(np.linspace(0.010, 0.030, 40), 0.95))
    assert med.value == pytest.approx(0.020) and p95.n_events == med.n_events == 40
    assert np.isnan(p95.spread) and p95.status == "measured"
    assert "resolution-limited" in p95.method and "p95" in p95.method and "5 s" in p95.method


def test_gvb_speed_p95_not_enough_data_after_the_filter():
    rows = {c.name: c for c in speeds.speed_constants(pd.DataFrame(columns=speeds.MOVE_COLUMNS), gvb_runs([0.03] * 5, 1.6, 60.0))}
    assert rows["gvb_speed_p95"].status == "not_enough_data" and np.isnan(rows["gvb_speed_p95"].value)


def test_gvb_speed_max_is_assumed_to_be_the_run_valve_drive():
    """Jay, 2026-12-14: the GV bypass is assumed to use the same drive as RV and BV (it has no command channel, so
    its top speed cannot be measured); the measured p95 stays as a lower-bound check."""
    mv = pd.concat([moves_frame("rv", "open", [0.080, 0.082, 0.078]), moves_frame("rv", "close", [0.079, 0.080, 0.081])])
    rows = {c.name: c for c in speeds.speed_constants(mv, gvb_runs(list(np.linspace(0.010, 0.030, 40)), 20.0, 60.0))}
    mx = rows["gvb_speed_max"]
    assert mx.status == "assumed" and mx.value == rows["rv_speed_open"].value and mx.unit == "turns/s"
    assert "same drive" in mx.method and "lower bound" in mx.method
    none = {c.name: c for c in speeds.speed_constants(pd.DataFrame(columns=speeds.MOVE_COLUMNS), pd.DataFrame())}
    assert none["gvb_speed_max"].status == "not_enough_data"                   # no RV speed to borrow


# ------------------------------------------------------------------ constants.csv

def test_constants_status_validated(tmp_path):
    ok = Constant("rv_speed_open", 0.08, "turns/s", 5, 0.01, "median of moves", "measured")
    write_constants([ok], tmp_path / "c.csv")
    back = pd.read_csv(tmp_path / "c.csv")
    assert list(back.columns) == COLUMNS == ["name", "value", "unit", "n_events", "spread", "method", "status"]
    assert set(STATUSES) == {"measured", "assumed", "verdict", "procedure_fallback", "not_enough_data", "default"}
    with pytest.raises(ValueError, match="status"):
        write_constants([Constant("x", 1.0, "s", 1, 0.0, "m", "guess")], tmp_path / "bad.csv")
    assert not (tmp_path / "bad.csv").exists()


def _write_read(tmp_path, rows):
    from fridge_twin.actuators.constants import read_constants
    write_constants(rows, tmp_path / "c.csv")
    return read_constants(tmp_path / "c.csv")


def test_read_constants_round_trip_types(tmp_path):
    nan = float("nan")
    got = _write_read(tmp_path, [
        Constant("rv_speed_open", 0.08, "turns/s", 5, 0.01, "m", "measured"),
        Constant("prime_minutes_top_up", 30.0, "min", 13, nan, "m", "procedure_fallback"),
        Constant("gvb_speed_max", 0.08, "turns/s", 93, nan, "m", "assumed"),
        Constant("pid_settling_time_min", nan, "min", 1, nan, "m", "not_enough_data"),
        Constant("interlock_fill_timer_verdict", "disabled", "", 58, nan, "m", "verdict"),
        Constant("interlock_fill_timer_resets_on_command", "no", "", 4, nan, "m", "verdict"),
        Constant("interlock_fill_timer_default", "off", "", 58, nan, "m", "default")])
    assert got == {"rv_speed_open": 0.08, "prime_minutes_top_up": 30.0, "gvb_speed_max": 0.08, "pid_settling_time_min": None,
                   "interlock_fill_timer_verdict": "disabled", "interlock_fill_timer_resets_on_command": "no",
                   "interlock_fill_timer_default": "off"}
    assert isinstance(got["rv_speed_open"], float) and got["pid_settling_time_min"] is None


def test_constant_rejects_values_outside_the_contract():
    nan = float("nan")
    bad = [lambda: Constant("a", "maybe", "", 1, nan, "m", "verdict"),
           lambda: Constant("a", "yes", "", 1, nan, "m", "default"),
           lambda: Constant("a", "on", "", 1, nan, "m", "verdict"),
           lambda: Constant("a", 0.5, "", 1, nan, "m", "default"),
           lambda: Constant("a", nan, "s", 4, nan, "m", "measured"),
           lambda: Constant("a", "enabled", "s", 4, nan, "m", "measured"),
           lambda: Constant("a", 3.0, "min", 1, nan, "m", "not_enough_data"),
           lambda: Constant("a", "unknown", "", 1, nan, "m", "not_enough_data"),
           lambda: Constant("a", 0.1, "turn/s", 4, nan, "m", "measured"),
           lambda: Constant("a", 0.1, "fills", 4, nan, "m", "measured")]
    for make in bad:
        with pytest.raises(ValueError):
            make()
    for word in ("enabled", "disabled", "unknown", "yes", "no"):
        Constant("a", word, "", 1, nan, "m", "verdict")
    for word in ("on", "off"):
        Constant("a", word, "", 1, nan, "m", "default")


def test_not_enough_data_writes_a_blank_value(tmp_path):
    write_constants([Constant("x", None, "min", 0, float("nan"), "m", "not_enough_data")], tmp_path / "c.csv")
    assert (tmp_path / "c.csv").read_text().splitlines()[1].startswith("x,,min,0,")


def test_read_constants_rejects_a_hand_edited_file(tmp_path):
    from fridge_twin.actuators.constants import read_constants
    p = tmp_path / "c.csv"
    p.write_text("name,value,unit,n_events,spread,method,status\nx,maybe,,3,,m,verdict\n")
    with pytest.raises(ValueError):
        read_constants(p)
    p.write_text("name,value,unit,n_events,spread,method,status\nx,1,s,3,,m,measured\nx,2,s,3,,m,measured\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_constants(p)


def test_interlock_rows_follow_the_contract(tmp_path):
    from fridge_twin.actuators import interlocks
    nan = float("nan")
    closes_ = pd.DataFrame({"close_id": ["C1"], "position_after": [0.0]})
    off = interlocks.interlock_constants(dict(verdict="disabled", limit_min=nan, resets_on_command=None, n=58, spread_min=nan, member_ids=[], evidence="e"),
                                         dict(verdict="unknown", n=3, trip_turns=[], evidence="e"), closes_)
    got = _write_read(tmp_path, off)
    assert got["interlock_fill_timer_limit_min"] is None and got["interlock_fill_timer_resets_on_command"] is None
    assert got["interlock_trip_position_turns"] == 0.5 and got["interlock_fill_timer_default"] == "off"     # the procedure value
    on = interlocks.interlock_constants(dict(verdict="enabled", limit_min=4.0, resets_on_command=None, n=5, spread_min=0.2, member_ids=[], evidence="e"),
                                        dict(verdict="enabled", n=3, trip_turns=[0.5, 0.5, 0.5], evidence="e"), closes_)
    got = _write_read(tmp_path, on)
    assert got["interlock_fill_timer_limit_min"] == 4.0 and got["interlock_fill_timer_resets_on_command"] == "unknown"


# ------------------------------------------------------------------ train only

def test_never_reads_l08_or_test(tmp_path, monkeypatch):
    root = fake_root(tmp_path / "root", with_store=True)
    (root / "timeline").mkdir()
    pd.DataFrame({"load_id": ["L06", "L07", "L08"],
                  "start": ["2024-06-05 15:21", "2024-06-10 13:02", "2024-06-25 13:39"],
                  "end": ["2024-06-10 08:06", "2024-06-21 11:29", "2024-07-08 14:04"],
                  "insert": "production", "top_cup": "NH3"}).to_csv(root / "timeline" / "target_loads.csv", index=False)
    assert TRAIN_LOADS == ("L06", "L07")
    wins = train_windows(root)
    assert [w[0] for w in wins] == [pd.Timestamp("2024-06-05 15:21", tz=CENTRAL), pd.Timestamp("2024-06-10 13:02", tz=CENTRAL)]
    days = [f"2024-06-{d:02d}" for d in (4, 5, 10, 21, 22, 25, 26)] + ["2024-07-08"]
    for day in days:
        rows = [(f"{day} 12:00:00", 50, 0, 0, 0, 0), (f"{day} 12:00:02", 50, 0, 0, 0, 0)]
        if day == "2024-06-05":                      # one real-looking ramp so the clock check has moving minutes
            ramp = np.clip((np.arange(0, 300, 1.6) - 30) * 0.02, 0, 3)
            rows = [(str(pd.Timestamp("2024-06-05 16:00:00") + pd.Timedelta(seconds=float(x))), 50, v, 0, v, 0)
                    for x, v in zip(np.arange(0, 300, 1.6), ramp)]
        write_day(root, "fridge_valve", day, rows)
        write_day(root, "GVBypass", day, [(f"{day} 12:00:00", 0.02), (f"{day} 12:00:02", 0.02)])
    ds = tmp_path / "ds"
    ds.mkdir()
    store = S.raw_cryo(root, "fridge_valve", "2024-06-05 16:00", "2024-06-05 16:06")["RV Pot"].resample("1min").mean()
    train = pd.DataFrame({"act__rv_pos_turns": store, "act__rv_cmd_turns": store, "act__bv_cmd_turns": 0.0,
                          "obs__heat_ex_top_ohm": 300.0})
    train.to_parquet(ds / "train.parquet")
    train.to_parquet(ds / "test.parquet")
    labels = tmp_path / "labels"
    (labels / "cache").mkdir(parents=True)
    (labels / "cache" / "logbook_entries.json").write_text('[{"id": 1, "log": "ELOG", "date": "2024-01-01 00:00", "author": "a", "category": "c", "subject": "s", "text": "t", "truncated": false}]')
    pd.DataFrame(columns=["entry", "ref_time", "stated_start", "stated_end"]).to_csv(labels / "logbook_mentions.csv", index=False)

    opened = []
    real_csv, real_pq = pd.read_csv, pd.read_parquet
    monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    out = tmp_path / "out"
    assert cli.main(["--data-root", str(root), "--dataset", str(ds), "--labels", str(labels),
                     "--out", str(out)]) == 0
    raw_days = {p.split("/")[-2] for p in opened if "cryo_control" in p}
    assert {"2024-06-05", "2024-06-10", "2024-06-21"} <= raw_days
    assert raw_days.isdisjoint({"2024-06-25", "2024-06-26", "2024-07-08", "2024-06-04", "2024-06-22"})
    assert not any(p.endswith("test.parquet") for p in opened)
    assert {"constants.csv", "valve_moves.csv", "report.md"} <= {p.name for p in out.iterdir()}
    assert (out / "plots" / "valve_moves.png").exists() and (out / "plots" / "closes_elapsed.png").exists()
    assert (out / "closes.csv").exists() and "## Interlocks" in (out / "report.md").read_text()
    c = pd.read_csv(out / "constants.csv", keep_default_na=False)
    assert {"rv_speed_open", "gvb_speed_max", "valve_cmd_delay", "interlock_fill_timer_default"} <= set(c.name)
    assert c.set_index("name").loc["interlock_fill_timer_default", "value"] == "off"
    speed = c[~c.name.str.startswith("interlock_") & (c.name != "priming_required")]     # priming_required is Jay's decision
    assert (speed.status == "not_enough_data").all()


# ------------------------------------------------------------------ gaps and the clock check

def test_valve_move_not_built_across_a_gap():
    raw = synthetic_valve()
    gappy = raw[(raw.index < raw.index[0] + pd.Timedelta(seconds=90)) |
                (raw.index > raw.index[0] + pd.Timedelta(hours=1))]                  # data missing mid-move, then settled
    later = gappy.copy()
    later.index = later.index + pd.Timedelta(hours=1)
    later[["Run Valve", "RV Pot"]] = 3.0
    both = pd.concat([gappy[gappy.index < gappy.index[0] + pd.Timedelta(seconds=90)], later.iloc[-50:]])
    assert speeds.valve_moves(both, "Run Valve", "RV Pot").empty
    assert len(speeds.valve_moves(raw, "Run Valve", "RV Pot")) == 1             # the same move without the gap


def test_gvb_run_not_bridged_over_a_gap():
    t = np.arange(0, 100, 1.6)
    g = np.where(t < 50, 0.02, np.minimum(0.02 + (t - 50) * 0.01, 0.32))
    t2 = np.arange(3700, 3800, 1.6)                                                  # an hour later, opening jumped
    t = np.r_[t, t2]
    g = np.r_[g, np.full(len(t2), 0.6)]
    raw = pd.DataFrame({"GVBypass Opening": g}, index=pd.Timestamp("2024-06-17 01:00", tz=CENTRAL)
                       + pd.to_timedelta(t, unit="s"))
    m = speeds.gvb_moves(raw)
    assert len(m) == 1 and m.d_turns.iloc[0] == pytest.approx(0.30, abs=0.02)
    assert m.speed_turns_s.iloc[0] == pytest.approx(0.01, rel=0.15)


def clock_series(shift_min=0):
    raw = synthetic_valve(speed=0.02, total=600)["RV Pot"]
    raw = raw.copy()
    flat = pd.Series(0.0, index=raw.index[-1] + pd.to_timedelta(np.arange(1, 20000) * 1.6, unit="s"))
    raw = pd.concat([raw, flat])                                                     # mostly a closed valve
    store = raw.resample("1min").mean()
    store.index = store.index + pd.Timedelta(minutes=shift_min)
    return raw, store


def test_clock_check_sees_a_slip_on_flat_data():
    raw, store = clock_series(0)
    assert speeds.clock_check(raw, store)["ok"]
    raw, slipped = clock_series(2)
    res = speeds.clock_check(raw, slipped)
    assert not res["ok"]
    assert res["median_abs_diff"] > 0.02
    raw, far = clock_series(300)                                                     # a 5 h slip: nothing lines up at all
    assert not speeds.clock_check(raw, far)["ok"]


def test_clock_check_unverified_without_moving_minutes():
    raw = pd.Series(0.0, index=pd.date_range("2024-06-17", periods=500, freq="1600ms", tz=CENTRAL))
    res = speeds.clock_check(raw, raw.resample("1min").mean())
    assert res["n_minutes"] == 0 and not res["ok"]


# ------------------------------------------------------------------ interlocks (#26)

from fridge_twin.actuators import interlocks as il                      # noqa: E402

DAY0 = pd.Timestamp("2024-06-15 12:00:00", tz=CENTRAL)


def ramp_cmd(t, start, end, level, rate=0.075):
    """Command that is 0, ramps to `level` at `start`, holds, ramps back to 0 at `end` (seconds)."""
    up = np.clip((t - start) * rate, 0, level)
    down = np.clip((end - t) * rate, 0, level)
    return np.minimum(up, down)


def raw_valves(rv=(10.0, 620.0), bv=(10.0, 630.0), level=3.0, dt=1.6, total=700.0, drop=()):
    t = np.arange(0, total, dt)
    df = pd.DataFrame({"Nose LHe Level": 50.0,
                       "Run Valve": ramp_cmd(t, *rv, level) if rv else 0.0,
                       "Bypass Valve": ramp_cmd(t, *bv, level) if bv else 0.0}, index=DAY0 + pd.to_timedelta(t, unit="s"))
    df["RV Pot"], df["BV Pot"] = df["Run Valve"], df["Bypass Valve"]
    df.index.name = "t"
    return df.drop(df.index[list(drop)]) if len(drop) else df


NO_MENTIONS = pd.DataFrame(columns=["entry", "ref_time", "stated_start", "stated_end"])
NO_ENTRIES = pd.DataFrame(columns=["id", "log", "date"])


def hex_series(raw, value=300.0):
    return pd.Series(value, index=pd.date_range(raw.index[0].floor("min"), raw.index[-1], freq="1min"))


def test_closes_detects_both_valves():
    raw = raw_valves()
    c = il.closes(raw, hex_series(raw), NO_MENTIONS, NO_ENTRIES)
    assert len(c) == 1 and c.valves.iloc[0] == "RV+BV" and bool(c.both_within_30s.iloc[0])
    assert 560 < c.open_s.iloc[0] < 580                                  # RV open at ~10 s, its close ramp starts at 620 - 40
    assert abs(c.since_cmd_s.iloc[0] - (c.open_s.iloc[0] - 40.0)) < 4    # the opening ramp is 40 s long
    assert c.position_after.iloc[0] < 0.05 and not bool(c.operator_logged.iloc[0])
    assert c.heat_ex_top_max_2min.iloc[0] == 300.0


def test_closes_single_valve_and_far_apart_valves_are_separate():
    raw = raw_valves(bv=(10.0, 400.0))
    c = il.closes(raw, hex_series(raw), NO_MENTIONS, NO_ENTRIES)
    assert list(c.valves) == ["BV", "RV"] and not c.both_within_30s.any()
    assert (c.close_id.nunique() == 2) and c.t.is_monotonic_increasing


def test_close_across_a_gap_is_not_a_close():
    raw = raw_valves()
    i = int(np.searchsorted((raw.index - raw.index[0]).total_seconds(), 560.0))
    gappy = raw.drop(raw.index[i:i + 12])                              # 20 s of data lost in the plateau, then it closes
    assert len(il.closes(gappy, hex_series(raw), NO_MENTIONS, NO_ENTRIES)) == 1        # a short plateau gap does not hide the close
    raw2 = raw_valves(rv=(10.0, 400.0), bv=None)
    t = (raw2.index - raw2.index[0]).total_seconds()
    k = int(np.searchsorted(t, 400 - 20))                              # 100 s hole right across the ramp-down
    hole = raw2.drop(raw2.index[k:k + 65])
    assert il.closes(hole, hex_series(raw2), NO_MENTIONS, NO_ENTRIES).empty


def test_operator_logged_from_mentions_and_entries():
    raw = raw_valves()
    t_close = DAY0 + pd.Timedelta(seconds=580)
    near = pd.DataFrame({"entry": ["ECL #1"], "ref_time": [str((t_close + pd.Timedelta(minutes=10)).tz_localize(None))],
                         "stated_start": [None], "stated_end": [None]})
    far = near.assign(ref_time=str((t_close + pd.Timedelta(minutes=40)).tz_localize(None)))
    assert il.closes(raw, hex_series(raw), near, NO_ENTRIES).operator_logged.iloc[0]
    assert il.closes(raw, hex_series(raw), near, NO_ENTRIES).logbook_ids.iloc[0] == "ECL #1"
    assert not il.closes(raw, hex_series(raw), far, NO_ENTRIES).operator_logged.iloc[0]
    entries = pd.DataFrame({"id": [77], "log": ["ELOG"], "date": [t_close + pd.Timedelta(minutes=14)]})
    got = il.closes(raw, hex_series(raw), far, entries)
    assert got.logbook_ids.iloc[0] == "ELOG #77" and got.operator_logged.iloc[0]


def make_closes(open_min, since_min=None, logged=None, pos=0.0):
    n = len(open_min)
    since = open_min if since_min is None else since_min
    return pd.DataFrame({"close_id": [f"C{i:03d}" for i in range(n)],
                         "t": pd.date_range("2024-06-10", periods=n, freq="1D", tz=CENTRAL),
                         "valves": "RV+BV", "both_within_30s": True,
                         "open_s": np.array(open_min) * 60.0, "since_cmd_s": np.array(since) * 60.0,
                         "position_after": pos, "heat_ex_top_max_2min": 300.0, "logbook_ids": "",
                         "operator_logged": [False] * n if logged is None else logged})


NO_OPENINGS = pd.DataFrame(columns=["t", "valve", "peak_turns", "open_s", "quiet_s", "closed"])


def openings_frame(quiet_min, peak=3.0):
    n = len(quiet_min)
    return pd.DataFrame({"t": pd.date_range("2024-06-10", periods=n, freq="1D", tz=CENTRAL), "valve": "RV",
                         "peak_turns": peak, "open_s": np.array(quiet_min) * 60.0,
                         "quiet_s": np.array(quiet_min) * 60.0, "closed": False})


def test_timer_enabled_when_unlogged_closes_cluster():
    v = il.timer_verdict(make_closes([10.0, 10.1, 10.2, 10.3, 10.4, 3.0, 25.0]), NO_OPENINGS)
    assert v["verdict"] == "enabled" and v["n"] == 5
    assert abs(v["limit_min"] - 10.2) < 0.01 and v["spread_min"] <= 0.41
    assert v["resets_on_command"] is None                                  # no command between opening and close: the clocks cannot be told apart


def test_timer_clock_from_opening_when_commands_do_not_restart_it():
    c = make_closes([10.0, 10.1, 10.2, 10.3], since_min=[10.0, 4.0, 7.0, 2.0])     # commands came mid-way, the close still came at 10 min
    v = il.timer_verdict(c, NO_OPENINGS)
    assert v["verdict"] == "enabled" and v["resets_on_command"] is False


def test_logged_closes_do_not_make_a_timer():
    c = make_closes([10.0, 10.1, 10.2, 10.3, 10.4], logged=[True] * 5)
    assert il.timer_verdict(c, NO_OPENINGS)["verdict"] == "unknown"


def test_timer_resets_on_command():
    c = make_closes([14.0, 31.0, 22.0, 45.0, 18.0], since_min=[10.0, 10.2, 10.1, 10.4, 10.3])
    v = il.timer_verdict(c, NO_OPENINGS)
    assert v["verdict"] == "enabled" and v["resets_on_command"] is True and abs(v["limit_min"] - 10.2) < 0.01


def test_timer_disabled_when_long_openings_untouched():
    v = il.timer_verdict(make_closes([3.0, 25.0]), openings_frame([15.0, 17.0, 686.0]))
    assert v["verdict"] == "disabled" and v["n"] == 3
    assert il.timer_verdict(make_closes([3.0, 25.0]), openings_frame([15.0, 17.0, 5.0]))["verdict"] == "unknown"
    assert il.timer_verdict(make_closes([3.0]), openings_frame([15.0, 17.0, 20.0], peak=0.3))["verdict"] == "unknown"   # a trickle feed is not a fill


def test_timer_unknown_with_two_cases():
    v = il.timer_verdict(make_closes([10.0, 10.1]), NO_OPENINGS)
    assert v["verdict"] == "unknown" and v["n"] == 2 and np.isnan(v["limit_min"])


def test_openings_that_outlast_a_cluster_contradict_it():
    v = il.timer_verdict(make_closes([10.0, 10.1, 10.2]), openings_frame([20.0, 25.0, 30.0]))
    assert v["verdict"] == "disabled" and "not a timer" in v["evidence"] and v["member_ids"] == []
    assert il.timer_verdict(make_closes([10.0, 10.1, 10.2]), openings_frame([20.0, 25.0, 9.0]))["verdict"] == "enabled"


def bv_cases(kinds, level=3.0, rate=0.08, dt=1.6):
    """One fill per kind, 40 min apart: the bypass at `level` turns from minute 2, Heat-Ex Top wet from minute 10 to 25.
    Then, 20 s after the wet stamp, the bypass command: `trip` ramps to 0.5 turns, holds 60 s, then ramps to 0 (the
    interlock, then the operator); `manual` ramps straight to 0; `open` stays open to minute 20; `closed` is a fill
    whose bypass was already shut when Heat-Ex Top went wet (not a test). Returns (raw bypass command, Heat-Ex Top)."""
    t0 = pd.Timestamp("2024-06-15 12:00", tz=CENTRAL)
    times, vals = [], []
    for k, kind in enumerate(kinds):
        start = t0 + pd.Timedelta(minutes=40 * k)
        t = np.arange(0, 40 * 60, dt)
        s = t - 20.0 - 600.0                                            # seconds since the bypass started closing
        cmd = np.clip((t - 120) * rate, 0, level)                       # opens at minute 2
        if kind == "trip":
            cmd = np.where(s >= 0, np.maximum(level - s * rate, 0.5), cmd)
            hold_end = (level - 0.5) / rate + 60
            cmd = np.where(s >= hold_end, np.maximum(0.5 - (s - hold_end) * rate, 0), cmd)
        elif kind == "manual":
            cmd = np.where(s >= 0, np.maximum(level - s * rate, 0), cmd)
        elif kind == "open":
            s2 = t - 1200.0
            cmd = np.where(s2 >= 0, np.maximum(level - s2 * rate, 0), cmd)
        elif kind == "closed":
            cmd = np.where(t >= 300, np.maximum(level - (t - 300) * rate, 0), cmd)
        times.append(start + pd.to_timedelta(t, unit="s"))
        vals.append(cmd)
    bv = pd.Series(np.concatenate(vals), index=times[0].append(times[1:]))
    idx = pd.date_range(t0, periods=40 * len(kinds), freq="1min", tz=CENTRAL)
    m = np.arange(len(idx)) % 40
    hex_ = pd.Series(np.where((m >= 10) & (m < 25), 1500.0, 300.0), index=idx)
    return bv, hex_


def test_heatex_enabled_when_the_bypass_stops_at_half_a_turn():
    """Fridge Fill Procedure: on a Heat-Ex Top trip "the software interlock sets [the bypass] at 0.5 turns"."""
    bv, hex_ = bv_cases(["trip"] * 3)
    v = il.heatex_verdict(bv, hex_)
    assert v["verdict"] == "enabled" and v["n"] == 3 and v["trip_turns"] == [pytest.approx(0.5)] * 3


@pytest.mark.parametrize("kind", ["manual", "open"])
def test_heatex_disabled_when_the_bypass_never_stops_at_half_a_turn(kind):
    bv, hex_ = bv_cases([kind] * 3)                                      # a hand close straight to 0, or left open
    v = il.heatex_verdict(bv, hex_)
    assert v["verdict"] == "disabled" and v["n"] == 3 and "2024-06-15 12:10" in v["evidence"]


def test_heatex_a_shut_bypass_is_no_test():
    bv, hex_ = bv_cases(["closed"] * 3)
    v = il.heatex_verdict(bv, hex_)
    assert v["verdict"] == "unknown" and v["n"] == 0
    assert il.heatex_verdict(*bv_cases(["trip"] * 3)[:1], hex_.where(hex_ < 1400, 300.0))["n"] == 0    # never wet


@pytest.mark.parametrize("n_cases", [1, 2])
def test_heatex_one_or_two_cases_are_unknown(n_cases):
    v = il.heatex_verdict(*bv_cases(["trip"] * n_cases))
    assert v["verdict"] == "unknown" and v["n"] == n_cases
    v = il.heatex_verdict(*bv_cases(["manual"] * n_cases))
    assert v["verdict"] == "unknown" and "fewer than 3" in v["evidence"]


def test_heatex_trips_and_misses_together_are_unknown():
    v = il.heatex_verdict(*bv_cases(["trip", "trip", "trip", "manual"]))
    assert v["verdict"] == "unknown" and "contradictory" in v["evidence"]


def test_heatex_crossings_of_one_fill_count_once():
    bv, hex_ = bv_cases(["manual"] * 3)
    one_fill = [(bv.index[0], bv.index[-1])]
    v = il.heatex_verdict(bv, hex_, one_fill)
    assert v["verdict"] == "unknown" and v["n"] == 1


def test_close_ends_of_one_fill_share_a_fill_start():
    raw = raw_valves(rv=(10.0, 620.0), bv=(10.0, 800.0), total=900.0)
    c = il.closes(raw, hex_series(raw), NO_MENTIONS, NO_ENTRIES)
    assert list(c.valves) == ["RV", "BV"] and c.fill_start.nunique() == 1


@pytest.mark.parametrize("timer", ["enabled", "disabled", "unknown"])
@pytest.mark.parametrize("heatex", ["enabled", "disabled", "unknown"])
def test_defaults_rule(timer, heatex):
    t = dict(verdict=timer, limit_min=10.2 if timer == "enabled" else float("nan"),
             resets_on_command=False if timer == "enabled" else None, n=5, spread_min=0.4, evidence="e", member_ids=[])
    h = dict(verdict=heatex, n=2, evidence="e", trip_turns=[0.5, 0.5, 0.5] if heatex == "enabled" else [])
    rows = {c.name: c for c in il.interlock_constants(t, h, make_closes([10.0]))}
    assert rows["interlock_heatex_top_default"].value == "on"                   # Jay, 2026-12-14: always on
    assert rows["interlock_fill_timer_default"].value == ("on" if timer == "enabled" else "off")
    assert rows["interlock_heatex_top_default"].status == rows["interlock_fill_timer_default"].status == "default"
    assert rows["interlock_heatex_top_verdict"].value == heatex and rows["interlock_fill_timer_verdict"].value == timer
    assert rows["interlock_fill_timer_verdict"].status == "verdict"
    assert (rows["interlock_fill_timer_limit_min"].status == "measured") == (timer == "enabled")
    assert "overfilling" in rows["interlock_heatex_top_default"].method        # why on
    assert {"interlock_trip_position_turns", "interlock_fill_timer_resets_on_command"} <= set(rows)
    trip = rows["interlock_trip_position_turns"]
    assert trip.value == pytest.approx(0.5) and "bypass" in trip.method
    assert trip.status == ("measured" if heatex == "enabled" else "procedure_fallback")


def test_constants_csv_stays_readable(tmp_path):
    t = dict(verdict="enabled", limit_min=10.2, resets_on_command=True, n=5, spread_min=0.4, evidence="e", member_ids=["C000", "C001", "C002"])
    h = dict(verdict="unknown", n=0, evidence="e", trip_turns=[])
    write_constants(il.interlock_constants(t, h, make_closes([10.0, 10.1, 10.2], pos=0.5)), tmp_path / "c.csv")
    c = pd.read_csv(tmp_path / "c.csv", keep_default_na=False).set_index("name")
    assert c.loc["interlock_fill_timer_verdict", "value"] == "enabled"
    assert c.loc["interlock_fill_timer_resets_on_command", "value"] == "yes"
    assert float(c.loc["interlock_trip_position_turns", "value"]) == 0.5
    assert c.loc["interlock_fill_timer_limit_min", "n_events"] == 5


def test_openings_quiet_stretch_and_peak():
    raw = raw_valves(rv=(10.0, 620.0), bv=None, level=3.0)
    o = il.openings(raw)
    assert len(o) == 1 and o.valve.iloc[0] == "RV" and o.peak_turns.iloc[0] == 3.0 and bool(o.closed.iloc[0])
    assert 520 < o.quiet_s.iloc[0] < 600                                  # from the end of the opening ramp to the start of the close


def test_openings_of_both_valves_are_one_opening():
    assert len(il.openings(raw_valves())) == 1                            # RV and BV opened together
    assert len(il.openings(raw_valves(bv=(300.0, 650.0)))) == 2


def test_short_clock_readings_are_no_timer():
    c = make_closes([0.1, 0.1, 0.2, 0.3], since_min=[0.0, 0.0, 0.0, 0.0])      # pulses: command right before the close
    assert il.timer_verdict(c, NO_OPENINGS)["verdict"] == "unknown"


# ------------------------------------------------------------------ events, lag matrix, milestones (#27)

def minute_index(n, start="2024-06-06 08:00"):
    return pd.date_range(pd.Timestamp(start, tz=CENTRAL), periods=n, freq="1min", name="t")


def first_order(n, t0, delay, tau, amp=10.0, noise=0.1, seed=0):
    """Flat series at 5 with a first-order step (delay, tau in minutes) starting at minute `t0`."""
    rng = np.random.default_rng(seed)
    m = np.arange(n) - t0
    y = 5.0 + np.where(m >= delay, amp * (1 - np.exp(-(m - delay) / tau)), 0.0)
    return pd.Series(y + rng.normal(0, noise, n), index=minute_index(n))


def test_response_first_order():
    from fridge_twin.actuators import lags
    s = first_order(300, 60, delay=7, tau=12)
    r = lags.response(s, s.index[60])
    assert r["responded"]
    assert abs(r["dead_min"] - 7) <= 1 and abs(r["tau_min"] - 12) <= 1


def test_no_response_flat():
    from fridge_twin.actuators import lags
    s = pd.Series(np.random.default_rng(1).normal(5, 0.1, 300), index=minute_index(300))
    s.iloc[100:] = 5.0 + np.random.default_rng(2).normal(0, 0.1, 200)
    r = lags.response(s, s.index[60])
    assert not r["responded"] and np.isnan(r["dead_min"])


def event_frame(rows):
    """rows: (action, minute offset, direction) -> the events() contract, all kept."""
    idx = minute_index(2000)
    return pd.DataFrame([dict(event_id=f"E{i:04d}", action=a, t=idx[m], direction=d, size=1.0, kept=True, drop_reason="")
                         for i, (a, m, d) in enumerate(rows)])


def test_overlapping_events_dropped_with_reason():
    from fridge_twin.actuators import lags
    idx = minute_index(1000)
    df = pd.DataFrame({"act__rv_cmd_turns": 0.0, "act__bv_cmd_turns": 0.0, "act__gvb_pos_turns": 0.0,
                       "act__sep_setpoint_slm": 20.0}, index=idx)
    df.iloc[300:, df.columns.get_loc("act__rv_cmd_turns")] = 3.0          # valve opens at 300 ...
    df.iloc[300:, df.columns.get_loc("act__sep_setpoint_slm")] = 10.0     # ... and the separator changes the same minute
    df.iloc[600:, df.columns.get_loc("act__gvb_pos_turns")] = 0.5         # a lone GVB step, quiet before it
    df.iloc[620:, df.columns.get_loc("act__gvb_pos_turns")] = 1.0         # a second one 20 min later: not quiet
    fills = pd.DataFrame({"fill_id": ["F1"], "start": ["2024-06-06 13:00"], "end": ["2024-06-06 13:40"],
                          "max_run_turns": [3.0], "max_bypass_turns": [0.0]})     # idx[300] is 13:00 Central
    ev = lags.events(df, fills, fills.iloc[:0].rename(columns={"fill_id": "non_fill_id"}))
    assert list(ev.columns[:7]) == ["event_id", "action", "t", "direction", "size", "kept", "drop_reason"]
    by = {(r.action, r.t): r for r in ev.itertuples()}
    rv, sep = by[("rv", idx[300])], by[("sep", idx[300])]
    assert not rv.kept and not sep.kept                                   # never attributed to both
    assert "overlap" in rv.drop_reason and "overlap" in sep.drop_reason
    g1, g2 = by[("gvb", idx[600])], by[("gvb", idx[620])]
    assert not g2.kept and "30 min" in g2.drop_reason                    # 20 min after another action change
    assert g1.kept and g1.drop_reason == ""                              # its follower is 20 min away: no overlap


def matrix_inputs(n_events, respond=True, gap=300):
    """One action ('rv') with `n_events` well-spaced events; obs 'obs__x' steps after each (or stays flat)."""
    n = gap * (n_events + 1)
    idx = minute_index(n)
    obs = pd.Series(np.random.default_rng(3).normal(5, 0.1, n), index=idx)
    rows = []
    for k in range(n_events):
        t0 = gap * (k + 1)
        if respond:
            obs += first_order(n, t0, delay=7, tau=12, seed=k).to_numpy() - 5.0
        rows.append(("rv", t0, "open"))
    df = pd.DataFrame({"obs__x": obs, "act__rv_cmd_turns": 0.0}, index=idx)
    return df, event_frame(rows)


def test_cell_no_response_below_n3():
    from fridge_twin.actuators import lags
    df, ev = matrix_inputs(2)
    m = lags.lag_matrix(df, ev, ["obs__x"]).set_index(["action", "observation"])
    cell = m.loc[("rv", "obs__x")]
    assert cell.n == 2 and cell.status == "not_enough_data"
    df, ev = matrix_inputs(5)
    cell = lags.lag_matrix(df, ev, ["obs__x"]).set_index(["action", "observation"]).loc[("rv", "obs__x")]
    assert cell.n == 5 and cell.status == "response" and cell.response_frac == 1.0
    assert abs(cell.dead_median - 7) <= 1 and abs(cell.tau_median - 12) <= 1
    df, ev = matrix_inputs(5, respond=False)
    cell = lags.lag_matrix(df, ev, ["obs__x"]).set_index(["action", "observation"]).loc[("rv", "obs__x")]
    assert cell.status == "no_response" and cell.response_frac < 0.5


def test_matrix_has_a_row_for_every_action_and_column():
    from fridge_twin.actuators import lags
    df, ev = matrix_inputs(4)
    m = lags.lag_matrix(df, ev, ["obs__x"])
    assert list(m.columns) == ["action", "observation", "dead_median", "dead_iqr", "tau_median", "tau_iqr", "n",
                               "response_frac", "xcorr_lag", "status"]
    assert set(m.action) == {"rv", "bv", "gvb", "sep"} and len(m) == 4
    assert (m[m.action != "rv"].status == "not_enough_data").all() and (m[m.action != "rv"].n == 0).all()


def test_milestones_order_and_blanks():
    from fridge_twin.actuators import lags
    idx = minute_index(400)
    df = pd.DataFrame({"obs__ann_plate_top_ohm": 1000.0, "obs__nose_lhe_pct": 0.0, "obs__heat_ex_bottom_ohm": 1000.0,
                       "obs__heat_ex_top_ohm": 1000.0, "der__fridge_t_k": 1.2}, index=idx)
    for col, step, val in [("obs__ann_plate_top_ohm", 5, 1500.0), ("obs__nose_lhe_pct", 12, 100.0),
                           ("obs__heat_ex_bottom_ohm", 20, 1430.0)]:
        df.iloc[10 + step:, df.columns.get_loc(col)] = val                 # top-up: opens at minute 10
    for col, val in [("obs__ann_plate_top_ohm", 1000.0), ("obs__nose_lhe_pct", 0.0), ("obs__heat_ex_bottom_ohm", 1000.0)]:
        df.iloc[100:, df.columns.get_loc(col)] = val                       # everything dries out before the cold fill
    df.iloc[210 + 5:, df.columns.get_loc("obs__ann_plate_top_ohm")] = 1500.0     # cold fill at 210: nose never fills
    df.iloc[210 + 30:, df.columns.get_loc("obs__heat_ex_top_ohm")] = 1450.0
    df.iloc[210 + 30:, df.columns.get_loc("obs__heat_ex_bottom_ohm")] = 1450.0
    fills = pd.DataFrame({"fill_id": ["F1", "F2"], "type": ["top_up", "cold_fill"],
                          "start": [idx[10].tz_localize(None).strftime("%Y-%m-%d %H:%M"), idx[210].tz_localize(None).strftime("%Y-%m-%d %H:%M")],
                          "end": [idx[30].tz_localize(None).strftime("%Y-%m-%d %H:%M")] * 2})
    m = lags.milestones(df, fills).set_index("fill_id")
    assert list(lags.milestones(df, fills).columns) == [
        "fill_id", "type", "t_open", "ap_top_min", "nose100_min", "heatex_bottom_min", "heatex_top_min",
        "ap_top_already", "nose100_already", "heatex_bottom_already", "heatex_top_already"]
    a, b = m.loc["F1"], m.loc["F2"]
    assert (a.ap_top_min, a.nose100_min, a.heatex_bottom_min) == (5, 12, 20) and pd.isna(a.heatex_top_min)
    assert a.ap_top_min < a.nose100_min < a.heatex_bottom_min
    assert b.ap_top_min == 5 and pd.isna(b.nose100_min) and b.heatex_top_min == 30 and pd.isna(b.heatex_bottom_min)


def test_milestone_heatex_bottom_follows_bath_temperature():
    from fridge_twin.actuators import lags
    idx = minute_index(120)
    df = pd.DataFrame({"obs__ann_plate_top_ohm": 1000.0, "obs__nose_lhe_pct": 0.0, "obs__heat_ex_top_ohm": 0.0,
                       "obs__heat_ex_bottom_ohm": 1300.0, "der__fridge_t_k": 4.0}, index=idx)     # 1300 ohm is wet at 4 K (~1255)
    fills = pd.DataFrame({"fill_id": ["F1"], "type": ["top_up"], "start": [idx[10].tz_localize(None).strftime("%Y-%m-%d %H:%M")],
                          "end": [idx[20].tz_localize(None).strftime("%Y-%m-%d %H:%M")]})
    m = lags.milestones(df, fills).iloc[0]                                    # a fixed 1400 ohm would call it dry
    assert m.heatex_bottom_already and pd.isna(m.heatex_bottom_min)           # already wet at the opening: blank, never 0
    assert not m.ap_top_already and pd.isna(m.ap_top_min)


def test_milestones_start_at_the_refined_opening():
    from fridge_twin.actuators import lags
    idx = minute_index(120)
    cmd = np.where(np.arange(120) >= 12, 3.0, 0.0)                            # the valve really opens at minute 12
    df = pd.DataFrame({"obs__ann_plate_top_ohm": np.where(np.arange(120) >= 17, 1500.0, 1000.0), "obs__nose_lhe_pct": 0.0,
                       "obs__heat_ex_top_ohm": 0.0, "obs__heat_ex_bottom_ohm": 0.0, "act__rv_cmd_turns": cmd,
                       "act__bv_cmd_turns": 0.0, "der__fridge_t_k": 1.2}, index=idx)
    fills = pd.DataFrame({"fill_id": ["F1"], "type": ["top_up"], "start": [idx[10].tz_localize(None).strftime("%Y-%m-%d %H:%M")],
                          "end": [idx[40].tz_localize(None).strftime("%Y-%m-%d %H:%M")], "max_run_turns": [3.0], "max_bypass_turns": [0.0]})
    m = lags.milestones(df, fills).iloc[0]
    ev = lags.events(df, fills, fills.iloc[:0].rename(columns={"fill_id": "non_fill_id"}))
    assert m.t_open == idx[12] == ev[(ev.action == "rv") & (ev.direction == "open")].t.iloc[0]
    assert m.ap_top_min == 5


def test_quantized_blip_on_a_constant_baseline_is_no_response():
    from fridge_twin.actuators import lags
    s = pd.Series(0.0, index=minute_index(300))
    s.iloc[60:] = 0.5                                                          # one quantum (the channel's step) for good
    s.iloc[100] = 0.0                                                          # so the channel resolution is 0.5
    assert lags.resolution(s) == 0.5
    assert lags.response(s, s.index[60])["responded"]                         # MAD 0 and no floor: spurious response
    assert not lags.response(s, s.index[60], floor=lags.resolution(s))["responded"]
    s.iloc[60:] = 2.0                                                          # four quanta: a real step
    assert lags.response(s, s.index[60], floor=0.5)["responded"]
    df, ev = matrix_inputs(5, respond=False)
    q = pd.Series(0.0, index=df.index)
    for t in ev.t:
        q[t:t + 60 * lags.MIN] = 0.5                                           # a one-quantum plateau after every event
    cell = lags.lag_matrix(df.assign(obs__q=q), ev, ["obs__q"]).set_index(["action", "observation"]).loc[("rv", "obs__q")]
    assert cell.n == 5 and cell.status == "no_response" and cell.response_frac == 0.0


def test_xcorr_lag_is_found_and_survives_a_gap():
    from fridge_twin.actuators import lags
    n = 600
    idx = minute_index(n)
    act = pd.Series(0.0, index=idx)
    obs = pd.Series(0.0, index=idx)
    ev = pd.DataFrame({"t": [idx[100], idx[300]]})
    for t0 in (100, 300):
        act.iloc[t0:] += 1.0
        obs.iloc[t0 + 7:] += 4.0
    assert lags._xcorr_lag(act, obs, ev) == 7
    gap = obs.drop(obs.index[103:108])                                         # minutes missing: no multi-minute jump
    assert lags._xcorr_lag(act, gap, ev) == 7



def test_history_rounds_up_to_5():
    from fridge_twin.actuators import lags
    obs = [f"obs__o{i}" for i in range(5)]
    base = dict(dead_iqr=1.0, tau_iqr=1.0, response_frac=1.0, xcorr_lag=0, status="response")
    def mat(totals):
        return pd.DataFrame([dict(action="rv", observation=o, dead_median=d, tau_median=t, n=6, **base)
                             for o, (d, t) in zip(obs, totals)])
    c = lags.history_constant(mat([(10, 5), (12, 6), (14, 4), (15, 4), (16, 5)]), obs)       # sums 15,18,18,19,21 -> p90 20.2
    assert c.name == "obs_history_min" and c.value == 25 and c.status == "measured" and c.unit == "min"
    c = lags.history_constant(mat([(10, 5)] * 5), obs)
    assert c.value == 15                                                      # exactly 15 stays 15
    none = mat([(10, 5)] * 5).assign(status="no_response")
    c = lags.history_constant(none, obs)
    assert c.status == "not_enough_data" and np.isnan(c.value)


# ------------------------------------------------------------------ GV-bypass PID as an ideal tracker (#28)

SEG_COLS = ["load", "segment_id", "start", "end", "mode", "p_setpoint_torr", "temp_setpoint_k", "confidence",
            "n_minutes", "resid_spread_torr"]


def pid_segments(rows):
    """rows: (load, first minute, last minute, mode, set point, confidence) on minute_index(); the segments table."""
    idx = minute_index(2000)
    out = []
    for k, (load, a, b, mode, sp, conf) in enumerate(rows):
        out.append(dict(load=load, segment_id=f"S{k:03d}", start=idx[a], end=idx[b], mode=mode, p_setpoint_torr=sp,
                        temp_setpoint_k=1.2, confidence=conf, n_minutes=b - a + 1, resid_spread_torr=1.0))
    return pd.DataFrame(out, columns=SEG_COLS)


def pid_frame(pressure, valve, nose=70.0):
    n = len(pressure)
    p = pd.Series(np.asarray(pressure, float), index=minute_index(n))
    return pd.DataFrame({"act__gvb_pos_turns": np.asarray(valve, float), "obs__fridge_1000_torr": p,
                         "obs__fridge_100_torr": p, "obs__nose_lhe_pct": nose}, index=p.index)


def step_response(n=400, t0=60, tau=10.0, lo=10.0, hi=100.0):
    m = np.arange(n) - t0
    return np.where(m < 0, lo, lo + (hi - lo) * (1 - np.exp(-np.clip(m, 0, None) / tau)))


def one_step(conf="high", valve=None, load="L06"):
    valve = np.full(400, 0.1) if valve is None else valve
    valve[380:386] = 0.28                                                      # the observed maximum, far from the step
    df = pid_frame(step_response(), valve)
    seg = pid_segments([(load, 0, 59, "pid", 10.0, "high"), (load, 60, 399, "pid", 100.0, conf)])
    return df, seg


def test_rise_and_settle_synthetic():
    from fridge_twin.actuators import pid
    df, seg = one_step()
    st = pid.pid_steps(df, seg)
    assert list(st.columns) == ["step_id", "t", "sp_from", "sp_to", "rise_min", "settle_min", "overshoot_pct", "saturated", "settle_censored"]
    assert len(st) == 1 and st.sp_from.iloc[0] == 10.0 and st.sp_to.iloc[0] == 100.0
    assert st.t.iloc[0] == df.index[60]
    assert abs(st.rise_min.iloc[0] - 10 * np.log(9)) <= 1.5                    # 10 -> 90 %: tau ln 9
    assert abs(st.settle_min.iloc[0] - 10 * np.log(18)) <= 1.5                 # band 5 Torr of a 90 Torr step: tau ln 18
    assert st.overshoot_pct.iloc[0] < 1 and not st.saturated.iloc[0]


def test_saturated_step_flagged():
    from fridge_twin.actuators import pid
    valve = np.full(400, 0.1)
    valve[60:80] = 0.28                                                        # pinned at the observed max during the rise
    df, seg = one_step(valve=valve)
    assert pid.valve_limits(df, seg) == (0.1, 0.28)
    assert bool(pid.pid_steps(df, seg).saturated.iloc[0])
    valve = np.full(400, 0.1)
    valve[60:80] = 0.0                                                         # or shut at 0
    df, seg = one_step(valve=valve)
    assert bool(pid.pid_steps(df, seg).saturated.iloc[0])


def test_low_confidence_segments_skipped():
    from fridge_twin.actuators import pid
    df, seg = one_step(conf="transition")
    assert pid.pid_steps(df, seg).empty
    df, seg = one_step(conf="low")
    assert pid.pid_steps(df, seg).empty
    df, seg = one_step(conf="medium")
    assert len(pid.pid_steps(df, seg)) == 1
    assert len(pid.pid_steps(df, seg, min_conf="high")) == 0


def test_l08_segments_ignored():
    from fridge_twin.actuators import pid
    df, seg = one_step(load="L08")
    assert pid.pid_steps(df, seg).empty
    valve = np.full(400, 0.1)
    valve[380:386] = 0.9
    df2, seg2 = one_step(valve=valve, load="L08")
    assert np.isnan(pid.valve_limits(df2, seg2)[1]) and pid.sawtooth(df2, seg2).empty
    df3, seg3 = one_step()
    assert pid.valve_limits(df3, pd.concat([seg3, seg2.assign(segment_id="X")]))[1] == 0.28


def test_manual_to_pid_is_a_step_and_a_gap_breaks_it():
    from fridge_twin.actuators import pid
    df = pid_frame(step_response(), np.full(400, 0.1))
    seg = pid_segments([("L06", 0, 59, "manual", 10.0, "low"), ("L06", 60, 399, "pid", 100.0, "high")])
    assert len(pid.pid_steps(df, seg)) == 1
    far = pid_segments([("L06", 0, 20, "manual", 10.0, "low"), ("L06", 60, 399, "pid", 100.0, "high")])
    assert pid.pid_steps(df, far).empty                                        # not consecutive: 39 min of nothing between
    same = pid_segments([("L06", 0, 59, "pid", 100.0, "high"), ("L06", 60, 399, "pid", 100.0, "high")])
    assert pid.pid_steps(df, same).empty                                       # the set point did not change


def test_step_timing_goes_by_timestamp_not_position():
    from fridge_twin.actuators import pid
    df, seg = one_step()
    gap = df.drop(df.index[70:75])                                             # five minutes lost inside the rise
    full = pid.pid_steps(df, seg).settle_min.iloc[0]
    assert abs(pid.pid_steps(gap, seg).settle_min.iloc[0] - full) <= 1.5


def saw_frame(amps, period=8.0, seg_len=100):
    n = seg_len * len(amps)
    m = np.arange(n)
    amp = np.repeat(np.asarray(amps, float), seg_len)
    valve = 0.1 + amp / 2 * np.sin(2 * np.pi * m / period)                     # peak-to-peak = amp
    df = pid_frame(np.full(n, 100.0), valve, nose=70.0)
    seg = pid_segments([("L07", k * seg_len, (k + 1) * seg_len - 1, "pid", 100.0, "high") for k in range(len(amps))])
    return df, seg


def test_sawtooth_period_recovered():
    from fridge_twin.actuators import pid
    df, seg = saw_frame([0.04], seg_len=240)
    s = pid.sawtooth(df, seg)
    assert list(s.columns) == ["segment_id", "period_min", "amplitude_turns", "nose_pct_median"]
    assert len(s) == 1 and abs(s.period_min.iloc[0] - 8) <= 0.5
    assert abs(s.amplitude_turns.iloc[0] - 0.04) <= 0.006 and s.nose_pct_median.iloc[0] == 70.0


def test_sawtooth_leaves_out_a_manual_full_open():
    """An operator fully opening the GV bypass at the end of a pid segment (after a TE hold or for a fill) is a hand
    move, not PID oscillation: the sawtooth is measured on the minutes before it only."""
    from fridge_twin.actuators import pid
    df, seg = saw_frame([0.01], seg_len=240)
    df.loc[df.index[200:230], "act__gvb_pos_turns"] = 0.237                    # 30 min fully open by hand
    df.loc[df.index[230:], "act__gvb_pos_turns"] = 0.0                         # then closed
    s = pid.sawtooth(df, seg)
    assert abs(s.amplitude_turns.iloc[0] - 0.01) <= 0.003 and abs(s.period_min.iloc[0] - 8) <= 0.5


def test_instabilities_are_the_top_5_percent_of_amplitude():
    from fridge_twin.actuators import pid
    df, seg = saw_frame([0.01] * 19 + [0.1])
    inst = pid.instabilities(df, seg)
    assert list(inst.segment_id) == ["S019"] and inst.nose_pct_median.iloc[0] == 70.0


def test_large_segments_are_ten_times_the_median_amplitude():
    from fridge_twin.actuators import pid
    saw = pd.DataFrame({"segment_id": [f"S{i:03d}" for i in range(8)], "period_min": 8.0,
                        "amplitude_turns": [0.010] * 5 + [0.2, 0.15, 0.09], "nose_pct_median": 100.0})
    assert list(pid.large_segments(saw).segment_id) == ["S005", "S006"]        # 0.09 is under 10 x 0.010
    assert pid.large_segments(saw.iloc[:2]).empty                              # fewer than 3 segments: no median to speak of


def test_pid_confirm_line_lists_every_large_segment_not_only_the_top_5_percent():
    from fridge_twin.actuators import pid
    inst = pd.DataFrame({"segment_id": ["S072"], "amplitude_turns": [0.235], "nose_pct_median": [100.0]})
    large = pd.DataFrame({"segment_id": ["S014", "S057", "S072"], "amplitude_turns": [0.19, 0.22, 0.235],
                          "nose_pct_median": [100.0, 97.8, 100.0]})
    line = pid.confirm_line(19, inst, large, median_amp=0.0099)
    assert line.startswith("PID instability episodes (relative, top 5 % of 19 segments): 1,")
    assert "S014" in line and "S057" in line and "S072" in line and "10 x the median" in line
    assert "dither" in line and "0.190 to 0.235" in line and "98 to 100 %" in line


def test_pid_report_sorts_the_sawtooth_table_and_says_most_sit_at_the_dither(tmp_path):
    s = pid_section_body(tmp_path, [0.01, 0.2, 0.01, 0.01, 0.03, 0.01])
    table = s.body.split("### Sawtooth per segment")[1].split("###")[0]
    ids = [ln.split("|")[1].strip() for ln in table.splitlines() if ln.startswith("| S")]
    assert ids[0] == "S001" and ids[1] == "S004" and len(ids) == 6             # largest amplitude first
    assert "dither" in s.body and "Most segments" in s.body
    assert "S001" in s.confirm[0]


def test_saw_interpolation_is_limited(monkeypatch):
    from fridge_twin.actuators import pid
    seen = {}
    real = pd.Series.interpolate
    monkeypatch.setattr(pd.Series, "interpolate", lambda self, *a, **k: (seen.update(k), real(self, *a, **k))[1])
    pid._saw_one(pd.Series(np.sin(np.arange(120) / 3.0), index=minute_index(120)))
    assert seen.get("limit") == 5


def test_censored_settling_time_is_nan_and_flagged():
    from fridge_twin.actuators import pid
    n = 400
    m = np.arange(n) - 60
    ramp = np.where(m < 239, 10.0, 100.0)                                       # reaches the band only at the window end (240 min)
    df = pid_frame(ramp, np.full(n, 0.1))
    seg = pid_segments([("L06", 0, 59, "pid", 10.0, "high"), ("L06", 60, 399, "pid", 100.0, "high")])
    st = pid.pid_steps(df, seg)
    assert "settle_censored" in st.columns
    assert np.isnan(st.settle_min.iloc[0]) and bool(st.settle_censored.iloc[0])
    df2, seg2 = one_step()
    ok = pid.pid_steps(df2, seg2)
    assert ok.settle_min.iloc[0] < 100 and not bool(ok.settle_censored.iloc[0])


def steps_frame(rise_lo, rise_hi, settle_lo, settle_hi, n=4):
    rows = []
    for k in range(n):
        for sp, r, s in ((10.0, rise_lo, settle_lo), (100.0, rise_hi, settle_hi)):
            rows.append(dict(step_id=len(rows), t=minute_index(5)[0], sp_from=1.0, sp_to=sp, rise_min=r + k * 0.1,
                             settle_min=s + k * 0.1, overshoot_pct=0.0, saturated=False))
    return pd.DataFrame(rows)


def test_bands_merged_when_similar():
    from fridge_twin.actuators import pid
    rows = pid.pid_constants(steps_frame(10, 12, 20, 24), (0.0, 0.28), n_segments=5)
    assert [r.name for r in rows] == ["pid_rise_time_min", "pid_settling_time_min", "gvb_min_turns", "gvb_max_turns"]
    rise = rows[0]
    assert rise.status == "measured" and rise.n_events == 8 and 10 <= rise.value <= 12.5
    assert rows[2].value == 0.0 and rows[3].value == 0.28 and rows[3].status == "measured"


def test_bands_split_when_they_differ_by_more_than_50_percent():
    from fridge_twin.actuators import pid
    rows = {r.name: r for r in pid.pid_constants(steps_frame(5, 20, 20, 24), (0.0, 0.28), n_segments=5)}
    assert {"pid_rise_time_min_low", "pid_rise_time_min_high"} <= set(rows)
    assert "pid_settling_time_min_low" not in rows                             # settling bands are within 50 %
    assert rows["pid_rise_time_min_low"].value < rows["pid_rise_time_min_high"].value


def test_constants_below_the_threshold_are_not_enough_data():
    from fridge_twin.actuators import pid
    rows = pid.pid_constants(steps_frame(5, 6, 9, 10, n=1).iloc[:2], (0.0, 0.28), n_segments=2)
    assert all(r.status == "not_enough_data" and np.isnan(r.value) for r in rows)
    sat = steps_frame(5, 6, 9, 10).assign(saturated=True)
    assert pid.pid_constants(sat, (0.0, 0.28), n_segments=5)[0].status == "not_enough_data"   # saturated steps do not count


# ------------------------------------------------------------------ separator priming (#29)

def prime_frame(n, sep):
    """Train-like frame: separator `sep(minute)` in slm; Ann-Plate Top dry, other probes dry."""
    idx = minute_index(n)
    return pd.DataFrame({"act__sep_setpoint_slm": [sep(i) for i in range(n)], "obs__ann_plate_top_ohm": 1000.0,
                         "obs__nose_lhe_pct": 0.0, "obs__heat_ex_bottom_ohm": 0.0, "obs__heat_ex_top_ohm": 0.0,
                         "der__fridge_t_k": 1.2}, index=idx)


def prime_fills(idx, rows):
    """rows: [(fill_id, type, open minute, reached_target)]"""
    return pd.DataFrame({"fill_id": [r[0] for r in rows], "type": [r[1] for r in rows],
                         "start": [idx[r[2]].tz_localize(None).strftime("%Y-%m-%d %H:%M") for r in rows],
                         "end": [idx[r[2] + 20].tz_localize(None).strftime("%Y-%m-%d %H:%M") for r in rows],
                         "reached_target": [r[3] for r in rows]})


def test_precool_counts_continuous_minutes():
    from fridge_twin.actuators import priming
    # 20 slm from minute 10 to 49 with a dip to 10 slm at minute 30; the valve opens at 50
    df = prime_frame(120, lambda i: 10.0 if i < 10 or i == 30 or i >= 50 else 20.0)
    df.iloc[60:, df.columns.get_loc("obs__ann_plate_top_ohm")] = 1500.0        # AP Top wet 10 min after the opening
    fills = prime_fills(df.index, [("F1", "top_up", 50, "heatex_bottom")])
    r = priming.precool(df, fills).iloc[0]
    assert r.precool_min == 19                                                 # minutes 31..49: the dip ends the run
    assert r.sep_slm == 20 and r.dead_ap_top_min == 10 and not r.ap_top_already and r.outcome == "filled"
    assert list(priming.precool(df, fills).columns) == priming.COLUMNS


def test_precool_is_by_timestamp_a_missing_minute_ends_the_run():
    from fridge_twin.actuators import priming
    df = prime_frame(120, lambda i: 20.0).drop(index=minute_index(120)[40])
    fills = prime_fills(minute_index(120), [("F1", "top_up", 50, "none")])
    r = priming.precool(df, fills).iloc[0]
    assert r.precool_min == 9 and r.outcome == "not_reached"                   # minutes 41..49; a positional count would say 50


def test_already_wet_fill_has_no_dead_time():
    from fridge_twin.actuators import priming
    df = prime_frame(120, lambda i: 20.0)
    df["obs__ann_plate_top_ohm"] = 1500.0                                      # wet at the opening
    fills = prime_fills(df.index, [("F1", "top_up", 50, "heatex_bottom")])
    r = priming.precool(df, fills).iloc[0]
    assert r.ap_top_already and np.isnan(r.dead_ap_top_min)


def knee_frame(slope_after=0.0, n=20, noise=0.5, seed=1, type_="top_up"):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 60, n)
    y = np.where(x < 30, 60 - 1.5 * x, 15 + slope_after * (x - 30)) + rng.normal(0, noise, n)
    return pd.DataFrame({"fill_id": [f"F{i}" for i in range(n)], "type": type_, "sep_slm": 20.0, "precool_min": x,
                         "dead_ap_top_min": y, "ap_top_already": False, "outcome": "filled"})


def test_knee_found_synthetic():
    from fridge_twin.actuators import priming
    k = priming.knee(knee_frame())
    assert k["accepted"] and abs(k["knee_min"] - 30) <= 4
    assert abs(k["slope_after"]) < 0.3 and k["n_before"] >= 4 and k["n_after"] >= 4


def test_no_knee_falls_back():
    from fridge_twin.actuators import priming
    from fridge_twin.actuators.constants import write_constants
    k = priming.knee(knee_frame(slope_after=-1.4))                             # keeps falling: no plateau
    assert not k["accepted"]
    rows = {c.name: c for c in priming.priming_constants(knee_frame(slope_after=-1.4))}
    assert rows["prime_minutes_top_up"].status == "procedure_fallback" and rows["prime_minutes_top_up"].value == 30
    assert rows["prime_minutes_cold_fill"].status == "procedure_fallback" and rows["prime_minutes_cold_fill"].value == 105
    assert not priming.knee(knee_frame(n=6))["accepted"]                       # fewer than 4 on each side


def test_priming_is_not_a_hard_requirement():
    """Jay, 2026-12-14: the environment does not enforce priming; the agent discovers whether precool helps. The
    prime_minutes_* rows stay as procedure references only."""
    from fridge_twin.actuators import priming
    rows = {c.name: c for c in priming.priming_constants(knee_frame(slope_after=-1.4))}
    req = rows["priming_required"]
    assert req.value == "off" and req.status == "default" and "agent" in req.method
    assert "reference only" in rows["prime_minutes_top_up"].method


def test_already_wet_fills_stay_out_of_the_fit():
    from fridge_twin.actuators import priming
    d = knee_frame()
    wet = d.iloc[:12].assign(ap_top_already=True, dead_ap_top_min=np.nan, fill_id="W")
    assert priming.knee(pd.concat([d, wet]))["accepted"] and priming.knee(pd.concat([d, wet]))["n_before"] + \
        priming.knee(pd.concat([d, wet]))["n_after"] == len(d)


def test_sparse_setpoints_are_not_constants():
    from fridge_twin.actuators import priming
    d = pd.concat([knee_frame(), knee_frame().iloc[:2].assign(sep_slm=30.0), knee_frame().iloc[:1].assign(sep_slm=40.0)])
    rows = {c.name: c for c in priming.priming_constants(d)}
    assert not any(n.startswith("prime_fills") for n in rows)                  # counts live in priming.csv and the report
    assert rows["prime_minutes_top_up"].status == "measured"                   # the 30/40 slm fills stay out of the 20 slm fit


def test_types_separate():
    from fridge_twin.actuators import priming
    d = pd.concat([knee_frame(type_="top_up"), knee_frame(slope_after=-1.4, type_="cold_fill").assign(fill_id="C")])
    rows = {c.name: c for c in priming.priming_constants(d)}
    assert rows["prime_minutes_top_up"].status == "measured" and 26 <= rows["prime_minutes_top_up"].value <= 34
    assert rows["prime_minutes_cold_fill"].status == "procedure_fallback" and rows["prime_minutes_cold_fill"].value == 105
    for c in rows.values():
        c.__post_init__()                                                      # every status is a valid one


def test_unprimed_fill_below_20_slm_enters_the_fit_with_precool_0():
    from fridge_twin.actuators import priming
    df = prime_frame(120, lambda i: 10.0 if i < 50 else 20.0)                  # 10 slm until the opening, 20 slm from minute 50 on
    fills = prime_fills(df.index, [("F1", "top_up", 50, "heatex_bottom")])
    r = priming.precool(df, fills).iloc[0]
    assert r.sep_slm == 10.0 and r.precool_min == 0                            # set point read at t_open - 1 min, not at the opening
    base = knee_frame()
    unprimed = base.iloc[:5].assign(sep_slm=10.0, precool_min=0.0, dead_ap_top_min=60.0, fill_id="U")
    with_u = {c.name: c for c in priming.priming_constants(pd.concat([base, unprimed]))}["prime_minutes_top_up"]
    without = {c.name: c for c in priming.priming_constants(base)}["prime_minutes_top_up"]
    assert with_u.n_events == without.n_events + 5                             # the 10 slm fills are the left side of the fit
    above = {c.name: c for c in priming.priming_constants(pd.concat([base, unprimed.assign(sep_slm=30.0)]))}["prime_minutes_top_up"]
    assert above.n_events == without.n_events                                  # priming above 20 slm stays out


def prime_section_inputs(tmp_path, n_fills, sep=lambda i: 20.0, minutes=4000):
    """train.parquet + fills.csv: the separator at 20 slm for days, top-ups that are already wet (no measurable dead time)."""
    df = prime_frame(minutes, sep)
    df["obs__ann_plate_top_ohm"] = 1500.0
    ds, lb = tmp_path / "ds", tmp_path / "lb"
    ds.mkdir(), lb.mkdir()
    df.to_parquet(ds / "train.parquet")
    fills = prime_fills(df.index, [(f"F{i}", "top_up", 2000 + 100 * i, "heatex_bottom") for i in range(n_fills)]).assign(load="L06")
    fills.to_csv(lb / "fills.csv", index=False)
    return ds, lb


def test_section_says_top_up_precool_runs_for_days_and_knee_is_unidentified(tmp_path):
    from fridge_twin.actuators import Context, priming
    ds, lb = prime_section_inputs(tmp_path, 12)
    out = tmp_path / "out"
    out.mkdir()
    s = priming.priming_section(Context(root=tmp_path, dataset=ds, labels=lb, out=out, windows=[]))
    assert "Top-up precool runs for days in hold (median 2550 min over 12 fills)" in s.body
    assert "cannot identify a top-up priming knee" in s.body and "procedure value" in s.body
    assert "set point is read at t_open - 1 min" in s.body and "below 20 slm" in s.body


def test_section_does_not_claim_days_when_precool_is_short(tmp_path):
    from fridge_twin.actuators import Context, priming
    ds, lb = prime_section_inputs(tmp_path, 12, sep=lambda i: 20.0 if i % 100 >= 70 else 10.0)    # 30 min of priming before each opening
    out = tmp_path / "out"
    out.mkdir()
    s = priming.priming_section(Context(root=tmp_path, dataset=ds, labels=lb, out=out, windows=[]))
    assert "runs for days" not in s.body


# ------------------------------------------------------------------ report close-out (#30)

def test_priming_verdict_sentences_do_not_touch_a_table(tmp_path):
    from fridge_twin.actuators import Context, priming
    ds, lb = prime_section_inputs(tmp_path, 12)
    out = tmp_path / "out"
    out.mkdir()
    lines = priming.priming_section(Context(root=tmp_path, dataset=ds, labels=lb, out=out, windows=[])).body.splitlines()
    for a, b in zip(lines, lines[1:]):
        assert not (a.startswith("|") and b.strip() and not b.startswith("|")), f"{b!r} follows a table row"


def test_priming_type_without_fills_says_no_fills():
    from fridge_twin.actuators import priming
    fit = pd.DataFrame({"type": ["top_up"], "precool_min": [10.0]})
    ktab = pd.DataFrame([dict(type="cold_fill", accepted=False, knee_min=np.nan, slope_after=np.nan)])
    text = " ".join(priming._verdicts(fit, ktab))
    assert "no fills" in text and "nan" not in text


def test_pid_report_says_instabilities_are_relative(tmp_path):
    from fridge_twin.actuators import Context, pid
    df, seg = saw_frame([0.01] * 19 + [0.1])
    ds = tmp_path / "ds"
    ds.mkdir()
    df.to_parquet(ds / "train.parquet")
    seg.to_csv(ds / "setpoint_segments.csv", index=False)
    s = pid.pid_section(Context(root=tmp_path, dataset=ds, labels=tmp_path, out=tmp_path, windows=[]))
    assert "relative" in s.body and "top 5 %" in s.body and "whatever the amplitude" in s.body


def test_report_starts_with_a_constants_summary_and_a_confirm_list(tmp_path):
    from fridge_twin.actuators import Context, Section
    from fridge_twin.actuators.constants import Constant
    from fridge_twin.actuators.report import write_outputs
    consts = [Constant("rv_speed_open", 0.08, "turns/s", 98, 0.002, "m", "measured"),
              Constant("interlock_fill_timer_verdict", "disabled", "", 58, np.nan, "58 openings stayed open", "verdict"),
              Constant("prime_minutes_top_up", 30.0, "min", 13, np.nan, "no clean knee", "procedure_fallback")]
    ctx = Context(root=tmp_path, dataset=tmp_path, labels=tmp_path, out=tmp_path, windows=[])
    write_outputs(ctx, [Section("A", "body A", consts[:2], confirm=["PID: 2 instability episodes"]), Section("B", "body B", consts[2:])], [],
                  confirmed={})
    text = (tmp_path / "report.md").read_text()
    summary, rest = text.split("## A", 1)
    assert "| name | value | unit | n | status |" in summary and "rv_speed_open" in summary
    assert "For Jay to confirm" in summary and "interlock_fill_timer_verdict" in summary and "58 openings stayed open" in summary
    assert "PID: 2 instability episodes" in summary
    assert "prime_minutes_top_up" in summary and "procedure value" in summary


def pid_section_body(tmp_path, amps):
    from fridge_twin.actuators import Context, pid
    df, seg = saw_frame(amps)
    ds = tmp_path / "ds"
    ds.mkdir()
    df.to_parquet(ds / "train.parquet")
    seg.to_csv(ds / "setpoint_segments.csv", index=False)
    return pid.pid_section(Context(root=tmp_path, dataset=ds, labels=tmp_path, out=tmp_path, windows=[]))


def test_pid_sentences_do_not_touch_a_table(tmp_path):
    lines = pid_section_body(tmp_path, [0.01] * 19 + [0.1]).body.splitlines()
    for a, b in zip(lines, lines[1:]):
        assert not (a.startswith("|") and b.strip() and not b.startswith("|")), f"{b!r} follows a table row"


def test_pid_nose_clause_branches():
    from fridge_twin.actuators import pid
    hi = pd.DataFrame({"nose_pct_median": [100.0, 98.0]})
    lo = pd.DataFrame({"nose_pct_median": [100.0, 40.0]})
    assert "does not match a falling nose" in pid.nose_clause(hi) and "98 to 100 %" in pid.nose_clause(hi)
    assert "does not match" not in pid.nose_clause(lo) and "consistent with a dropping nose" in pid.nose_clause(lo)
    assert "unknown" in pid.nose_clause(pd.DataFrame({"nose_pct_median": [np.nan]}))
    assert "No episode" in pid.nose_clause(hi.iloc[0:0])


def test_pid_report_compares_episode_with_the_logs(tmp_path):
    s = pid_section_body(tmp_path, [0.01] * 19 + [0.1])
    assert "flagged episodes occurred at nose level 70 %, so some are consistent with a dropping nose level" in s.body   # saw_frame: nose 70


def test_pid_confirm_line_single_value_and_unknown_nose():
    from fridge_twin.actuators import pid
    one = pd.DataFrame({"amplitude_turns": [0.235], "nose_pct_median": [100.0]})
    assert pid.confirm_line(19, one) == \
        "PID instability episodes (relative, top 5 % of 19 segments): 1, amplitude 0.235 turns, nose level 100 %"
    two = pd.DataFrame({"amplitude_turns": [0.2, 0.3], "nose_pct_median": [np.nan, np.nan]})
    line = pid.confirm_line(40, two)
    assert "amplitude 0.200 to 0.300 turns" in line and "nose level unknown" in line and "nan" not in line


# ------------------------------------------------------------------ final fix wave: M1, M3, M4, M5

def test_too_few_fills_for_a_knee_says_so():
    from fridge_twin.actuators import priming
    few = {c.name: c for c in priming.priming_constants(knee_frame(n=6))}["prime_minutes_top_up"]
    assert few.status == "procedure_fallback" and "too few fills for a knee fit (need 8)" in few.method and "no clean knee" not in few.method
    flat = {c.name: c for c in priming.priming_constants(knee_frame(slope_after=-1.4, n=20))}["prime_minutes_top_up"]
    assert flat.status == "procedure_fallback" and "no clean knee in 20 fills" in flat.method


def test_lag_status_uses_an_underscore():
    from fridge_twin.actuators import lags
    assert "no_response" in lags.STATUSES and "no" + " response" not in lags.STATUSES


def test_drop_summary_gives_reasons_and_counts_per_action():
    from fridge_twin.actuators import lags
    rv = "overlap: rv open at 14:24, 0 min after"
    ev = pd.DataFrame({"action": "bv", "kept": False,
                       "drop_reason": [rv] * 3 + ["overlap: gvb up at 20:29, 0 min after", "another action change within 30 min before: rv close at 20:10"]})
    text = lags.drop_summary(ev)
    assert text.startswith("5 dropped") and "3 overlap with rv" in text and "1 overlap with gvb" in text
    assert "1 another action change within 30 min before (rv)" in text


def _missing_files_ctx(tmp_path):
    from fridge_twin.actuators import Context
    (tmp_path / "ds").mkdir(exist_ok=True)
    return Context(root=tmp_path, dataset=tmp_path / "ds", labels=tmp_path / "lb", out=tmp_path, windows=[])


@pytest.mark.parametrize("step,name", [("priming_section", "fills.csv"), ("pid_section", "setpoint_segments.csv"), ("lag_section", "selection.csv")])
def test_skipped_step_warns_on_stderr_naming_the_file(tmp_path, capsys, step, name):
    from fridge_twin.actuators import lags, pid, priming
    mod = {"priming_section": priming, "pid_section": pid, "lag_section": lags}[step]
    sec = getattr(mod, step)(_missing_files_ctx(tmp_path))
    err = capsys.readouterr().err
    assert name in err and "skipped" in err
    assert "Skipped" in sec.body                                                 # the report still says so


def test_report_moves_confirmed_items_out_of_the_confirm_list(tmp_path):
    """A verdict Jay confirmed at the value now in the data is listed as confirmed, with his note; a confirmation of
    a different value (the data changed since) leaves the item to confirm, naming the old value."""
    from fridge_twin.actuators import Context, Section
    from fridge_twin.actuators.constants import Constant
    from fridge_twin.actuators.report import write_outputs
    consts = [Constant("interlock_fill_timer_verdict", "disabled", "", 58, np.nan, "58 openings stayed open", "verdict"),
              Constant("interlock_heatex_top_verdict", "enabled", "", 3, np.nan, "3 trips", "verdict")]
    ctx = Context(root=tmp_path, dataset=tmp_path, labels=tmp_path, out=tmp_path, windows=[])
    confirmed = {"interlock_fill_timer_verdict": ("disabled", "no timer, default off"),
                 "interlock_heatex_top_verdict": ("unknown", "most likely off in early June")}
    write_outputs(ctx, [Section("A", "body A", consts)], [], confirmed=confirmed, decided="2026-12-14")
    text = (tmp_path / "report.md").read_text().split("## A", 1)[0]
    todo, done = text.split("### For Jay to confirm")[1].split("### Confirmed by Jay (2026-12-14)")
    assert "interlock_fill_timer_verdict" in done and "no timer, default off" in done
    assert "interlock_fill_timer_verdict" not in todo
    assert "interlock_heatex_top_verdict" in todo and "confirmed as unknown" in todo
