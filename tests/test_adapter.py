import pandas as pd
import pytest

from fridge_twin import sources as S
from fridge_twin.dataset.adapter import GROUPS, RAW_CHANNELS, SpinQuest2024

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None
needs_store = pytest.mark.skipif(ROOT is None, reason="Data_Analaysis store not available")


def test_columns_unique_and_prefixed():
    cols = [c.column for c in RAW_CHANNELS]
    assert len(cols) == len(set(cols))
    for c in RAW_CHANNELS:
        assert c.group in GROUPS and c.column.startswith(c.group + "__"), c


UNIT_SUFFIX = {"_turns": "turn", "_torr": "Torr", "_psi": "psi", "_ohm": "ohm", "_slm": "slm", "_pct": "%",
               "_k": "K", "_l": "L"}


def test_column_suffix_matches_the_unit_and_source_names_a_channel():
    """A column named ..._torr must be in Torr, etc.; every raw source is 'device/record:Channel'."""
    for c in RAW_CHANNELS:
        suffix = next((s for s in UNIT_SUFFIX if c.column.endswith(s)), None)
        if suffix:
            assert c.unit == UNIT_SUFFIX[suffix], c
        assert c.description, c
        assert "/" in c.source and (":" in c.source or c.source.startswith("pol/")), c


def test_core_channels_are_in_the_catalogue():
    cols = {c.column for c in RAW_CHANNELS}
    assert {"act__rv_pos_turns", "act__bv_pos_turns", "act__gvb_pos_turns", "obs__nose_lhe_pct",
            "obs__fridge_1000_torr", "obs__fridge_100_torr", "obs__ann_plate_top_ohm",
            "ctx__magnet_lhe_l", "ctx__magnet_return_torr", "phys__polarization_pct",
            "phys__cernox7_k"} <= cols


@needs_store
def test_store_ids_exist():
    known = set(pd.read_csv(ROOT / "Data" / "_store" / "channels.csv").channel_id)
    assert {c.source for c in RAW_CHANNELS} <= known


@needs_store
def test_l06_raw_blanks_production_insert_sensors():
    src = SpinQuest2024(ROOT)
    ld = src.loads(["L06"]).iloc[0]
    f = src.raw(ld)
    assert f.index[0] == ld.start and f.index[-1] == ld.end and f.index.is_unique
    assert len(f) == int((ld.end - ld.start) / pd.Timedelta(minutes=1)) + 1
    assert f["phys__cernox7_k"].isna().all() and f["obs__insert_2_ohm"].isna().all()
    assert f["obs__ann_plate_top_ohm"].notna().mean() > 0.9
    assert {c.column for c in RAW_CHANNELS} == set(f.columns)


@needs_store
def test_l07_keeps_cernox_and_polarization():
    src = SpinQuest2024(ROOT)
    f = src.raw(src.loads(["L07"]).iloc[0])
    assert f["phys__cernox7_k"].notna().mean() > 0.5
    assert f["phys__polarization_pct"].notna().sum() > 100


def T(s):
    return pd.Timestamp(s, tz="America/Chicago")


def _in_te(te, t):
    return ((te.start <= T(t)) & (te.end >= T(t))).any()


@needs_store
def test_te_periods_use_logbook_confirmed_times():
    te = SpinQuest2024(ROOT).te_periods()
    assert _in_te(te, "2024-06-12 19:46") and _in_te(te, "2024-06-12 20:21")
    assert not _in_te(te, "2024-06-12 16:00")         # the timeline's guessed window
    assert _in_te(te, "2024-07-02 15:45") and not _in_te(te, "2024-07-02 17:30")
    assert _in_te(te, "2024-07-01 15:14") and _in_te(te, "2024-07-01 18:55")
    assert not _in_te(te, "2024-06-26 20:30")         # a T1/hold at 100 Torr, not a TE
    assert _in_te(te, "2024-06-28 16:30")
    assert te.evidence.str.len().gt(0).all()
