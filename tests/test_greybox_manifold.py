"""The return side of the grey-box twin (#40): the return manifold, the Main Return #1 and Separator Return gauges,
and the rule that every observation comes from the twin or from replayed context."""

import math

import numpy as np
import pytest

from fridge_twin.env import OBS_CHANNELS, FillEnv, StepInput
from fridge_twin.greybox import manifold
from fridge_twin.greybox.backend import PLACEHOLDER_CHANNELS, REPLAYED_CHANNELS, GreyBoxBackend
from fridge_twin.greybox.params import GreyBoxParams

from .test_env import act, episode, frame

P = GreyBoxParams()
RETURN_CHANNELS = ("obs__separator_return_torr", "obs__return_manifold_psi", "obs__main_return_1_psi")


def settle(inflow_slm: float, minutes: int = 30, p0: float = 0.0) -> float:
    p = p0
    for _ in range(minutes):
        p, _ = manifold.advance_minute(p, inflow_slm, P)
    return p


# --------------------------------------------------------------------------- manifold gas volume


def test_more_inflow_raises_the_manifold_pressure():
    ps = [settle(q) for q in (0.0, 20.0, 100.0, 300.0, 450.0, 600.0)]
    assert ps[0] == pytest.approx(0.0, abs=1e-9)
    assert all(b > a for a, b in zip(ps, ps[1:]))


def test_pressure_follows_inflow_with_the_volume_lag():
    """A step in inflow raises the pressure over time, not instantly (the manifold is a gas volume)."""
    p = 0.0
    p1, mean1 = manifold.advance_minute(p, 480.0, P)
    assert 0.0 < mean1 <= p1 <= manifold.steady_psi(480.0, P) + 1e-9


def test_outflow_rises_steeply_past_the_relief():
    """PSV400HE opens at 3 psi: the outflow's slope past it dwarfs the recovery line's just below it."""
    below = (manifold.outflow_slm(2.95, P) - manifold.outflow_slm(2.85, P)) / 0.1
    above = (manifold.outflow_slm(3.15, P) - manifold.outflow_slm(3.05, P)) / 0.1
    assert above > 100.0 * max(below, 1e-9)
    assert manifold.outflow_slm(3.0, P) < manifold.outflow_slm(3.1, P) - 100.0


def test_relief_caps_the_pressure_near_3_psi_even_for_huge_inflow():
    assert 3.0 < settle(2000.0) < 3.5


def test_no_negative_pressure():
    p = 2.0
    for _ in range(60):                                     # inflow stops: the manifold empties to the recovery line
        p, mean = manifold.advance_minute(p, 0.0, P)
        assert p >= 0.0 and mean >= 0.0
    assert p == pytest.approx(0.0, abs=1e-6)
    rng = np.random.default_rng(1)
    for q in rng.uniform(-200.0, 900.0, 200):               # negative (zero-offset) flow readings count as no flow
        p, mean = manifold.advance_minute(p, float(q), P)
        assert p >= 0.0 and mean >= 0.0 and math.isfinite(p)


def test_steady_pressure_inverts_the_outflow():
    for q in (10.0, 200.0, 480.0, 1500.0):
        assert manifold.outflow_slm(manifold.steady_psi(q, P), P) == pytest.approx(q, rel=1e-6)


def test_main_return_1_sits_above_the_manifold_and_rises_with_main_flow():
    a = manifold.main_return_1_psi(0.5, 10.0, P)
    assert manifold.main_return_1_psi(0.5, 200.0, P) > a
    assert manifold.main_return_1_psi(1.0, 10.0, P) > a


# --------------------------------------------------------------------------- Separator Return gauge


def test_separator_return_torr_is_magnet_return_minus_an_offset_growing_with_separator_flow():
    v10, sat10 = manifold.separator_return_torr(780.0, 10.64, P)
    v20, _ = manifold.separator_return_torr(780.0, 20.64, P)
    assert not sat10
    assert 770.0 < v20 < v10 < 780.0                       # train: ~6 Torr below at 10 slm, ~10 at 20 slm


def test_separator_return_gauge_saturates_at_825_and_is_flagged():
    v, sat = manifold.separator_return_torr(900.0, 10.0, P)      # true value beyond the gauge
    assert v == pytest.approx(manifold.GAUGE_PIN_TORR) and sat
    v, sat = manifold.separator_return_torr(825.068, 10.0, P)    # the magnet gauge itself is pinned: censored
    assert v == pytest.approx(manifold.GAUGE_PIN_TORR) and sat


# --------------------------------------------------------------------------- in the backend


def sentinel_episode(n=40, **cols):
    """Recording whose return-side channels hold values the twin would never produce, so a copy shows."""
    f = frame(n=n, **cols)
    f["ctx__magnet_return_torr"] = 780.0
    f["obs__separator_return_slm"] = 10.64
    f["obs__separator_return_torr"] = -111.0
    f["obs__main_return_1_psi"] = -222.0
    f.loc[f.index[1:], "obs__return_manifold_psi"] = -333.0
    return episode(f)


def test_return_channels_come_from_the_twin():
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": sentinel_episode(), "setpoint_k": 1.8})
    for _ in range(5):
        _, _, _, _, info = env.step(act())
        for c in RETURN_CHANNELS:
            assert env.obs[c] > 0.0, c
        assert env.obs["obs__separator_return_torr"] < 780.0
        assert {"manifold_psi", "manifold_in_slm", "separator_return_saturated"} <= set(info["extras"])


def test_manifold_rises_with_the_replayed_magnet_side_flow():
    calm, busy = sentinel_episode(), sentinel_episode(obs__magret_bypass_return_slm=443.74)
    out = {}
    for name, ep in (("calm", calm), ("busy", busy)):
        env = FillEnv(GreyBoxBackend())
        env.reset(options={"episode": ep, "setpoint_k": 1.8})
        for _ in range(5):
            env.step(act())
        out[name] = env.obs["obs__return_manifold_psi"]
    assert out["busy"] > out["calm"] + 0.1


# --------------------------------------------------------------------------- magnet-side flow above full scale


def magnet_fill_frame(n=40, psi=1.5, fridge_slm=20.0):
    """A magnet fill: the bypass meter pinned from minute 5 on, the recorded manifold held at `psi` there."""
    f = frame(n=n)
    f["obs__main_return_slm"] = fridge_slm
    f["obs__magret_bypass_return_slm"] = 5.0
    f["obs__return_manifold_psi"] = 0.05
    f.loc[f.index[5:], "obs__magret_bypass_return_slm"] = manifold.BYPASS_FULL_SCALE_SLM
    f.loc[f.index[5:], "obs__return_manifold_psi"] = psi
    return f


def test_magnet_side_flow_is_estimated_only_where_the_meter_is_pinned():
    f = magnet_fill_frame()
    q = manifold.magnet_side_flow_slm(f, P)
    assert np.isnan(q[:5]).all()
    assert (q[5:] >= manifold.BYPASS_FULL_SCALE_SLM).all()
    assert manifold.magnet_side_flow_slm(frame(n=10), P).shape == (10,)          # no pin: all NaN
    assert np.isnan(manifold.magnet_side_flow_slm(frame(n=10), P)).all()


def test_estimate_closes_the_manifold_balance_on_the_recording():
    """Held at 1.5 psi with 20 slm metered: the estimate is what the recovery line passes at 1.5 psi, minus 20."""
    q = manifold.magnet_side_flow_slm(magnet_fill_frame(psi=1.5), P)
    assert q[20] == pytest.approx(manifold.outflow_slm(1.5 - P.manifold_offset_psi, P) - 20.0, rel=1e-9)
    assert manifold.magnet_side_flow_slm(magnet_fill_frame(psi=2.4), P)[20] > q[20]      # higher pressure, more flow


def test_estimate_never_falls_below_the_full_scale():
    """The meter says at least 443.74 slm: a low recorded manifold does not pull the estimate under it."""
    q = manifold.magnet_side_flow_slm(magnet_fill_frame(psi=0.0), P)
    assert q[20] == pytest.approx(manifold.BYPASS_FULL_SCALE_SLM)


def test_replaying_a_magnet_fill_tracks_the_recorded_manifold_and_keeps_the_pinned_reading():
    f = magnet_fill_frame(psi=2.0)
    f["obs__separator_return_slm"] = 0.0
    ep = episode(f)
    b = GreyBoxBackend()
    b.reset(ep)
    pinned_q = manifold.BYPASS_FULL_SCALE_SLM
    for step in range(1, 30):
        out = b.step(StepInput(step=step, valves_end={"rv": 0.0, "bv": 0.0, "gvb": 0.0},
                               valves_mean={"rv": 0.0, "bv": 0.0, "gvb": 0.0}, separator_slm=0.0, gv_mode="manual",
                               gv_setpoint_torr=None, context=ep.context_at(step)))
    assert out.obs["obs__magret_bypass_return_slm"] == pinned_q                      # the channel stays recorded
    assert out.extras["magret_bypass_in_slm"] > pinned_q                              # the inflow uses the estimate
    # the twin's own Main Return replaces the recording's 20 slm: the twin sits off 2.0 psi by that difference only
    q = manifold.outflow_slm(2.0 - P.manifold_offset_psi, P) - 20.0 + out.obs["obs__main_return_slm"]
    assert out.obs["obs__return_manifold_psi"] == pytest.approx(manifold.steady_psi(q, P) + P.manifold_offset_psi,
                                                               abs=0.02)


def test_agent_fill_gas_still_raises_the_manifold_during_a_magnet_fill():
    """The estimate reads only the recording: gas the twin adds on top of the operator's raises the manifold."""
    f = magnet_fill_frame(psi=1.5)
    side = manifold.ReturnSide(P)
    est = manifold.magnet_side_flow_slm(f, P)
    rec = {c: float(f[c].iat[10]) for c in ("obs__magnet_return_slm", "obs__magret_bypass_return_slm")}
    out = {}
    for extra in (0.0, 150.0):
        side.reset({"obs__return_manifold_psi": 1.5}, est)
        for step in range(5, 25):
            o = side.step(20.0 + extra, 0.0, rec, 780.0, step)
        out[extra] = o["obs__return_manifold_psi"]
    assert out[0.0] == pytest.approx(1.5, abs=0.02)
    assert out[150.0] > out[0.0] + 0.1


def test_manifold_resets_from_the_first_recorded_minute():
    f = frame(n=10)
    f["obs__return_manifold_psi"] = 1.2
    b = GreyBoxBackend()
    b.reset(episode(f))
    assert b.returns.p_psi == pytest.approx(1.2 - P.manifold_offset_psi)


def test_return_channels_are_neither_placeholders_nor_replayed():
    assert not set(RETURN_CHANNELS) & set(PLACEHOLDER_CHANNELS + REPLAYED_CHANNELS)


@pytest.mark.xfail(bool(PLACEHOLDER_CHANNELS), strict=True,
                   reason="the resistor placeholders are removed by #38 / #39 on their own branches")
def test_no_observation_is_a_placeholder_copy_except_replayed_context():
    """Issue #40: every channel the agent sees comes from the twin, except the three replayed context channels."""
    f = frame(n=20)
    rng = np.random.default_rng(2)
    reset_reads = {"obs__nose_lhe_pct", "obs__fridge_1000_torr", "obs__fridge_100_torr", "obs__separator_return_slm"}
    marked = [c for c in OBS_CHANNELS if c.startswith("obs__") and c not in set(REPLAYED_CHANNELS) | reset_reads]
    for c in marked:                                         # after the reset minute: nothing physical reads this
        f.loc[f.index[1:], c] = -1000.0 - rng.uniform(0, 1, len(f) - 1)
    env = FillEnv(GreyBoxBackend())
    env.reset(options={"episode": episode(f), "setpoint_k": 1.8})
    for t in range(1, 6):
        env.step(act())
        assert [c for c in marked if env.obs[c] == f[c].iat[t]] == []
        for c in REPLAYED_CHANNELS:
            assert env.obs[c] == f[c].iat[t]
