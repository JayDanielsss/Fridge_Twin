"""The baffle node (#38, spec *Baffle node*, state 5 `T_baf`) and the gas-cooled node it is an instance of.

A gas-cooled node is a lump of metal that takes heat by conduction from the 300 K top flange, `G (T_top - T)`, and
gives it to gas streams with perfect heat exchange: each stream enters at its own temperature and leaves at the
node's, taking `w m_dot c_p (T - T_in)`. Its equilibrium is the conductance-weighted mean

    T_eq = (G T_top + c_p sum w m_dot T_in) / (G + c_p sum w m_dot),

so more gas means a colder node, and no gas means the flange temperature. With a heat capacity C the node relaxes
toward T_eq with the time constant C / (G + c_p sum w m_dot); over one sub-step the coefficients are constant, so
the update is exact (stable for any step).

The baffle (one copper node, "ideal" in the spec) is cooled by the separator gas, which goes up through the upper
baffles (weight 1, entering at the separator temperature), and by the nose exhaust, which goes up the centre bore
and touches the baffles only there (a fitted weight in [0, 1], entering at the bath temperature). So the separator
set point drives Baffle Top. The level-resistor dry nodes (resistors.py) reuse `equilibrium_of`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CP_HE_J_PER_KG_K = 5193.0       # helium gas c_p (monatomic ideal gas, 5/2 R / M), J/(kg K)
T_TOP_K = 300.0                 # the fridge's top flange (room temperature)


@dataclass(frozen=True)
class BaffleNode:
    """The baffle node's parameters. Defaults are the spec's priors; resistors.DEFAULT_MODEL carries the values
    fitted on train (`python -m fridge_twin.greybox resistors`)."""
    g_w_per_k: float = 0.1 / (T_TOP_K - 30.0)   # ASME paper: baffle conduction leak ~0.1 W at 30 K with MLI
    w_exhaust: float = 0.5                      # nose-exhaust coupling weight in [0, 1] (prior: halfway)
    c_j_per_k: float = 50.0                     # heat capacity (prior: a few hundred g of copper at ~100 K)
    t_top_k: float = T_TOP_K
    t_sep_k: float = 2.5                        # the separator gas enters at the separator temperature (ASME paper)

    def __post_init__(self):
        if self.g_w_per_k <= 0 or self.c_j_per_k <= 0 or not 0.0 <= self.w_exhaust <= 1.0:
            raise ValueError("baffle: G > 0, C > 0 and the exhaust weight in [0, 1]")


def equilibrium_of(g_w_per_k: float, t_top_k: float, streams) -> tuple[float, float]:
    """(T_eq, k) of a gas-cooled node: `streams` is an iterable of (kg/s, inlet K) with the weights applied;
    k = G + c_p sum m_dot (W/K) is the total conductance, the node's time constant being C / k."""
    k, q = g_w_per_k, g_w_per_k * t_top_k
    for m, t_in in streams:
        if m > 0.0:
            k += CP_HE_J_PER_KG_K * m
            q += CP_HE_J_PER_KG_K * m * t_in
    return q / k, k


def _streams(sep_kg_s: float, exhaust_kg_s: float, t_exhaust_k: float, node: BaffleNode):
    return ((sep_kg_s, node.t_sep_k), (node.w_exhaust * exhaust_kg_s, t_exhaust_k))


def equilibrium(sep_kg_s: float, exhaust_kg_s: float, t_exhaust_k: float, node: BaffleNode) -> float:
    """The baffle temperature the gas flows would hold it at (K)."""
    return equilibrium_of(node.g_w_per_k, node.t_top_k, _streams(sep_kg_s, exhaust_kg_s, t_exhaust_k, node))[0]


def step(t_baf: float, sep_kg_s: float, exhaust_kg_s: float, t_exhaust_k: float, dt: float,
         node: BaffleNode) -> float:
    """Advance the baffle temperature by `dt` seconds (exact for constant flows over the step)."""
    t_eq, k = equilibrium_of(node.g_w_per_k, node.t_top_k, _streams(sep_kg_s, exhaust_kg_s, t_exhaust_k, node))
    return t_eq + (t_baf - t_eq) * math.exp(-k * dt / node.c_j_per_k)
