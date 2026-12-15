"""Black-box twin models (#7): one step API for the GRU and the transformer, one rollout, the loss."""

import pytest

torch = pytest.importorskip("torch")

from fridge_twin.blackbox.config import TwinConfig  # noqa: E402
from fridge_twin.blackbox.models import build_model, loss, rollout  # noqa: E402

FAMILIES = ["gru", "transformer"]


def _small(family):
    return build_model(TwinConfig.for_family(family, hidden=16, d_model=16, heads=2, window=8))


def _inputs(B=3, H=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 14, generator=g), torch.randn(B, 18, generator=g), torch.randn(B, H, 18, generator=g)


@pytest.mark.parametrize("family", FAMILIES)
def test_rollout_shapes_and_nonnegative_lhe(family):
    torch.manual_seed(0)
    z0, x0, x = _inputs()
    z, lhe = rollout(_small(family).eval(), z0, x0, x)
    assert z.shape == (3, 12, 14) and lhe.shape == (3, 12)
    assert torch.isfinite(z).all() and (lhe >= 0).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_open_loop_step_ignores_teacher(family):
    torch.manual_seed(0)
    m = _small(family).eval()
    z0, x0, x = _inputs()
    a, _ = rollout(m, z0, x0, x)
    b, _ = rollout(m, z0, x0, x, z_teacher=None)
    t1, _ = rollout(m, z0, x0, x, z_teacher=torch.randn(3, 12, 14))
    t2, _ = rollout(m, z0, x0, x, z_teacher=torch.randn(3, 12, 14))
    assert torch.equal(a, b)
    assert not torch.allclose(t1, t2)          # teacher forcing does use the teacher
    assert torch.allclose(t1[:, 0], t2[:, 0])  # ... but never for the first minute (z0)


@pytest.mark.parametrize("family", FAMILIES)
def test_outputs_respect_clip_bounds(family):
    torch.manual_seed(0)
    z0, x0, x = _inputs()
    lo, hi = torch.full((14,), -0.1), torch.full((14,), 0.1)
    z, _ = rollout(_small(family).eval(), z0, x0, 50 * x, lo_z=lo, hi_z=hi)
    assert (z >= -0.1 - 1e-6).all() and (z <= 0.1 + 1e-6).all()


def _loss(pred, true, sat_low=None, sat_high=None):
    p, t = torch.tensor([[[pred] + [0.0] * 13]]), torch.tensor([[[true] + [0.0] * 13]])
    lo = torch.zeros(1, 1, 14, dtype=torch.bool) if sat_low is None else sat_low
    hi = torch.zeros(1, 1, 14, dtype=torch.bool) if sat_high is None else sat_high
    z = torch.zeros(1, 1)
    return float(loss(p, t, lo, hi, z, z, torch.ones(1, 1, dtype=torch.bool), w_lhe=1.0))


def test_saturated_high_target_costs_nothing_above_the_limit():
    hi = torch.zeros(1, 1, 14, dtype=torch.bool)
    hi[0, 0, 0] = True
    assert _loss(2.0, 1.0, sat_high=hi) == 0.0
    assert _loss(2.0, 1.0) > 0.0


def test_saturated_high_target_costs_below_it():
    hi = torch.zeros(1, 1, 14, dtype=torch.bool)
    hi[0, 0, 0] = True
    assert _loss(0.0, 1.0, sat_high=hi) > 0.0


def test_saturated_low_target_costs_nothing_below_the_limit():
    lo = torch.zeros(1, 1, 14, dtype=torch.bool)
    lo[0, 0, 0] = True
    assert _loss(-1.0, 0.0, sat_low=lo) == 0.0 and _loss(1.0, 0.0, sat_low=lo) > 0.0


def test_nan_targets_are_masked():
    assert _loss(5.0, float("nan")) == 0.0


def test_lhe_term_is_masked_for_unknown_fills():
    p, t = torch.zeros(1, 1, 14), torch.zeros(1, 1, 14)
    f = torch.zeros(1, 1, 14, dtype=torch.bool)
    args = (p, t, f, f, torch.tensor([[2.0]]), torch.tensor([[0.0]]))
    assert float(loss(*args, torch.tensor([[True]]), w_lhe=1.0)) > 0.0
    assert float(loss(*args, torch.tensor([[False]]), w_lhe=1.0)) == 0.0


@pytest.mark.parametrize("family", FAMILIES)
def test_minute_zero_inputs_set_the_initial_state(family):
    torch.manual_seed(0)
    m = _small(family).eval()
    z0, x0, x = _inputs()
    a, _ = rollout(m, z0, x0, x)
    b, _ = rollout(m, z0, x0 + 1.0, x)
    assert not torch.allclose(a[:, 0], b[:, 0])


@pytest.mark.parametrize("family", FAMILIES)
def test_lhe_is_exactly_zero_when_the_head_says_none(family):
    m = _small(family).eval()
    with torch.no_grad():
        m.lhe_head.bias.fill_(-5.0)
        m.lhe_head.weight.zero_()
    z0, x0, x = _inputs()
    _, lhe = rollout(m, z0, x0, x)
    assert (lhe == 0).all()


def test_rollout_bookkeeping_shifts_the_magnet_input_by_the_cumulative_extra_draw():
    from fridge_twin.blackbox.data import EXO_FEATURES
    mag = EXO_FEATURES.index("magnet_lhe_l_bookkept")
    seen = []

    class Probe(torch.nn.Module):
        def init_state(self, z0, x0):
            return None

        def step(self, state, z_prev, x):
            seen.append(float(x[0, mag]))
            return None, torch.zeros_like(z_prev), torch.full((x.shape[0],), 2.0)

    z0, x0, x = torch.zeros(1, 14), torch.zeros(1, 18), torch.zeros(1, 4, 18)
    op = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    rollout(Probe(), z0, x0, x, bookkeep=(mag, 0.5), op_draw=op)
    # cumulative (twin - operator) before each minute: 0, 2, 3, 5 litres; z shift = -litres / std(0.5)
    assert seen == pytest.approx([0.0, -4.0, -6.0, -10.0])
