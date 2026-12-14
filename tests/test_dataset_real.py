"""The episode dataset on the real L06-L08 data. Skipped when Data_Analaysis is not there."""

from pathlib import Path

import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.dataset.adapter import FRIDGE_100_SATURATION_TORR, GROUPS

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None

pytestmark = pytest.mark.skipif(ROOT is None, reason="Data_Analaysis store not available")
MIN = pd.Timedelta(minutes=1)


@pytest.fixture(scope="module")
def built(real_dataset):
    out, paths = real_dataset
    return out, paths, pd.read_parquet(paths["train"]), pd.read_parquet(paths["test"])


def test_no_l08_minute_in_train(built):
    _, _, train, test = built
    l08 = S.target_loads(ROOT, ["L08"]).iloc[0]
    assert not ((train.index >= l08.start) & (train.index <= l08.end)).any()
    assert set(train.lbl__split) == {"train"} and set(test.lbl__split) == {"test"}
    assert set(train.ctx__load) == {"L06", "L07"} and set(test.ctx__load) == {"L08"}


def test_rows_are_every_load_minute(built):
    _, _, train, test = built
    ld = S.target_loads(ROOT, ["L06", "L07", "L08"])
    n = int(sum((r.end - r.start) / MIN + 1 for r in ld.itertuples()))
    assert len(train) + len(test) == n
    assert train.index.is_unique and test.index.is_unique
    assert str(train.index.tz) == S.CENTRAL


def test_columns_prefixed_and_documented(built):
    out, _, train, _ = built
    cols = pd.read_csv(out / "columns.csv")
    assert set(train.columns) == set(cols.name)
    assert all(c.split("__")[0] in GROUPS for c in train.columns)
    assert (cols.group == cols.name.str.split("__").str[0]).all()
    assert cols.description.notna().all() and cols.source.notna().all()


def test_channel_values_are_physical(built):
    """Each core channel stays inside what its sensor can read (catches a swapped or rescaled channel).
    The pressure gauges read a little below 0 at vacuum (offset)."""
    _, _, train, test = built
    d = pd.concat([train, test])
    ranges = {"obs__nose_lhe_pct": (-10, 110), "act__rv_pos_turns": (-0.5, 10), "act__bv_pos_turns": (-0.5, 10),
              "obs__fridge_1000_torr": (-1, 800), "obs__fridge_100_torr": (-1, FRIDGE_100_SATURATION_TORR + 1),
              "obs__ann_plate_top_ohm": (500, 3000), "obs__heat_ex_bottom_ohm": (500, 3000),
              "obs__separator_return_slm": (-1, 200), "der__fridge_t_k": (0.9, 5.3),
              "ctx__magnet_lhe_l": (0, 200)}
    for c, (lo, hi) in ranges.items():
        v = d[c].dropna()
        assert len(v) > 0.5 * len(d), c
        assert v.between(lo, hi).all(), (c, v.min(), v.max())
    # Fridge/100 agrees with Fridge/1000 where both read
    both = d[(d.obs__fridge_100_torr > 20) & (d.obs__fridge_100_torr < 90)]
    assert ((both.obs__fridge_100_torr - both.obs__fridge_1000_torr).abs() < 5).mean() > 0.95


def test_every_episode_minute_has_a_setpoint(built):
    _, _, train, test = built
    for df in (train, test):
        ep = df[df.lbl__episode_id.notna()]
        assert ep.ctx__temp_setpoint_k.notna().all()


def test_physics_columns_present(built):
    _, _, train, test = built
    for c in ("phys__polarization_pct", "phys__te_measurement", "phys__cernox7_k"):
        assert c in test.columns
    assert test.phys__te_measurement.sum() > 0
    assert test.phys__cernox7_k.notna().mean() > 0.5


def test_fills_match_label_table(built, logbook_cache):
    _, _, train, test = built
    from fridge_twin.labels.pipeline import build
    lab = build(ROOT, cache_dir=logbook_cache)
    got = set(pd.concat([train, test]).lbl__fill_id.dropna())
    assert got == set(lab.fills.fill_id)


def test_partial_build_writes_only_train(tmp_path, logbook_cache):
    from fridge_twin.dataset.build import build_dataset
    paths = build_dataset(ROOT, ["L07"], tmp_path, cache_dir=logbook_cache)
    assert (tmp_path / "train.parquet").exists() and not (tmp_path / "test.parquet").exists()
    assert "test" not in paths


def test_data_card_and_plots(built):
    out, paths, _, _ = built
    card = (out / "data_card.md").read_text()
    for s in ("Insert 5", "train", "test", "| L06", "| L07", "| L08", "Missing data", "SetpointParams",
              "cold_fill", "`non_causal`", "10 Torr above 100 Torr"):
        assert s in card, s
    cols = pd.read_csv(out / "columns.csv")
    assert set(cols.name[cols.non_causal]) >= {"ctx__temp_setpoint_k", "act__gvb_p_setpoint_torr"}
    for load in ("L06", "L07", "L08"):
        assert (out / "plots" / f"setpoint_{load}.png").exists()


def test_dry_l06_night_is_marked_dry(built):
    _, _, train, _ = built
    assert train.loc[pd.Timestamp("2024-06-06 03:00", tz="America/Chicago"), "ctx__temp_setpoint_conf"] == "dry"


def test_jul3_600_torr_hold_is_used(built):
    _, _, _, test = built
    w = test.loc[pd.Timestamp("2024-07-03 05:40", tz="America/Chicago"):pd.Timestamp("2024-07-03 06:15", tz="America/Chicago")]
    assert w.act__gvb_p_setpoint_torr.isin([590, 600]).all()


def test_jul6_false_full_reading_is_a_fault_and_dry(built):
    _, _, _, test = built
    r = test.loc[pd.Timestamp("2024-07-06 12:00", tz="America/Chicago")]
    assert r.lbl__nose_level_fault and r.ctx__temp_setpoint_conf == "dry"
    assert test.lbl__nose_level_fault.sum() > 500


def test_heat_ex_top_wet_plateau_is_not_flagged(built):
    """Jul 3 2024 18:30: Heat-Ex Top wet at ~1550 ohm, its chip's wet value; no fault column marks it."""
    _, _, _, test = built
    assert "lbl__heat_ex_top_fault" not in test
    assert test.loc[pd.Timestamp("2024-07-03 18:30", tz="America/Chicago"), "obs__heat_ex_top_ohm"] > 1500


def test_jul7_hold_staircase_is_stale(built):
    _, _, _, test = built
    w = test.loc[pd.Timestamp("2024-07-07 04:45", tz="America/Chicago"):pd.Timestamp("2024-07-07 05:40", tz="America/Chicago")]
    assert w.lbl__nose_level_stale.mean() > 0.8


def test_card_lists_nose_probe_limits(built):
    out, _, _, _ = built
    card = (out / "data_card.md").read_text()
    for s in ("Nose level probe", "saturates", "ECL #6181", "Jul 6", "HOLD", "Jun 6 20:00", "ECL #5863",
              "ECL #5448", "Jul 6 21:10"):
        assert s in card, s
