"""report.md and constants.csv: joins the sections of the characterization steps.

Each step module owns a `*_section(ctx) -> Section` (it computes, writes its own tables and plots into
`ctx.out`, and returns its Markdown and constants). `__main__.STEPS` lists them; nothing here changes when a
step is added.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from ..util import md_table
from . import Context, Section
from .constants import COLUMNS, Constant, write_constants


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if v != v else f"{v:.4g}"
    return str(v)


def summary(sections: list[Section]) -> str:
    """Every constant (name, value, unit, n, status), then what the maintainer should confirm: the verdicts with their
    evidence, the procedure fallbacks, and each section's own `confirm` lines."""
    consts: list[Constant] = [c for s in sections for c in s.constants]
    table = pd.DataFrame([dict(name=c.name, value=_fmt(c.value), unit=c.unit, n=c.n_events, status=c.status) for c in consts])
    verdicts = [f"- `{c.name}` = **{c.value}** (n = {c.n_events}): {c.method}" for c in consts if c.status == "verdict"]
    fallbacks = [f"- `{c.name}` = {_fmt(c.value)} {c.unit}: not measured, the procedure value stands ({c.method})."
                 for c in consts if c.status == "procedure_fallback"]
    extra = [f"- {line}" for s in sections for line in s.confirm]
    return "\n".join(["## Summary", "", md_table(table), "### For Jay to confirm", "",
                      *(verdicts + extra + fallbacks or ["_nothing_"]), ""])


def write_outputs(ctx: Context, sections: list[Section], argv: list[str]) -> dict[str, Path]:
    """Join the sections into report.md and constants.csv under `ctx.out`."""
    write_constants([c for s in sections for c in s.constants], ctx.out / "constants.csv")
    cmd = " ".join(["python -m fridge_twin.actuators", *argv])
    head = ["# Actuator characterization (#4)", "",
            f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `{cmd}`. "
            "Train loads only (L06, L07); L08 and the test split are never read.", ""]
    parts = [summary(sections)] + [f"## {s.title}\n\n{s.body}" for s in sections]
    (ctx.out / "report.md").write_text("\n".join(head) + "\n" + "\n".join(parts))
    return {"constants": ctx.out / "constants.csv", "report": ctx.out / "report.md"}
