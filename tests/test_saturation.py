import numpy as np
import pandas as pd

from fridge_twin.dataset.saturation import SATURATION, saturated


def _frame(**cols):
    idx = pd.date_range(pd.Timestamp("2024-06-17 00:00", tz="America/Chicago"), periods=5, freq="1min")
    return pd.DataFrame(cols, index=idx)


def test_flags_readings_at_or_beyond_the_limit():
    f = _frame(obs__fridge_100_torr=[50.0, 124.9, 125.234, 125.23, np.nan],
               obs__separator_return_torr=[700.0, 825.068, 825.024, 824.0, 825.068])
    out = saturated(f)
    assert out.lbl__sat_fridge_100_torr_high.tolist() == [False, False, True, True, False]
    assert out.lbl__sat_separator_return_torr_high.tolist() == [False, True, True, False, True]


def test_nose_probe_is_saturated_at_both_ends():
    out = saturated(_frame(obs__nose_lhe_pct=[100.0, 99.5, 50.0, 0.0, -5.005]))
    assert out.lbl__sat_nose_lhe_pct_high.tolist() == [True, False, False, False, False]
    assert out.lbl__sat_nose_lhe_pct_low.tolist() == [False, False, False, True, True]


def test_every_flag_column_is_a_bool_label_and_a_missing_channel_gives_no_flag():
    out = saturated(_frame(obs__nose_lhe_pct=[100.0] * 5))
    assert all(c.startswith("lbl__sat_") for c in out.columns)
    assert all(out[c].dtype == bool for c in out.columns)
    assert set(out.columns) == {f"lbl__sat_{col.split('__', 1)[1]}_{side}"
                                for col, limits in SATURATION.items() for side, _ in limits}
    assert not out.lbl__sat_fridge_100_torr_high.any()


def test_the_four_observation_channels_and_magnet_return_are_covered():
    assert {"obs__nose_lhe_pct", "obs__fridge_100_torr", "obs__separator_return_torr",
            "obs__magret_bypass_return_slm", "ctx__magnet_return_torr"} <= set(SATURATION)
