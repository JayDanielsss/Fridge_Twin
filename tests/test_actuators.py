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


# ------------------------------------------------------------------ constants.csv

def test_constants_status_validated(tmp_path):
    ok = Constant("rv_speed_open", 0.08, "turn/s", 5, 0.01, "median of moves", "measured")
    write_constants([ok], tmp_path / "c.csv")
    back = pd.read_csv(tmp_path / "c.csv")
    assert list(back.columns) == COLUMNS == ["name", "value", "unit", "n_events", "spread", "method", "status"]
    assert set(STATUSES) == {"measured", "verdict", "procedure_fallback", "not_enough_data", "default"}
    with pytest.raises(ValueError, match="status"):
        write_constants([Constant("x", 1.0, "s", 1, 0.0, "m", "guess")], tmp_path / "bad.csv")
    assert not (tmp_path / "bad.csv").exists()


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
    pd.DataFrame({"act__rv_pos_turns": store}).to_parquet(ds / "train.parquet")
    pd.DataFrame({"act__rv_pos_turns": store}).to_parquet(ds / "test.parquet")

    opened = []
    real_csv, real_pq = pd.read_csv, pd.read_parquet
    monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real_csv(p, *a, **k))[1])
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real_pq(p, *a, **k))[1])
    out = tmp_path / "out"
    assert cli.main(["--data-root", str(root), "--dataset", str(ds), "--labels", str(tmp_path / "none"),
                     "--out", str(out)]) == 0
    raw_days = {p.split("/")[-2] for p in opened if "cryo_control" in p}
    assert {"2024-06-05", "2024-06-10", "2024-06-21"} <= raw_days
    assert raw_days.isdisjoint({"2024-06-25", "2024-06-26", "2024-07-08", "2024-06-04", "2024-06-22"})
    assert not any(p.endswith("test.parquet") for p in opened)
    assert {"constants.csv", "valve_moves.csv", "report.md"} <= {p.name for p in out.iterdir()}
    assert (out / "plots" / "valve_moves.png").exists()
    c = pd.read_csv(out / "constants.csv")
    assert {"rv_speed_open", "gvb_speed_max", "valve_cmd_delay"} <= set(c.name)
    assert (c.status == "not_enough_data").all()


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
