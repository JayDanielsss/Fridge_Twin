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
from .decisions import CONFIRMED, DECIDED


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if v != v else f"{v:.4g}"
    return str(v)


def _same(a, b) -> bool:
    return a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-9)


def summary(sections: list[Section], confirmed: dict | None = None, decided: str = DECIDED) -> str:
    """Every constant (name, value, unit, n, status), then what the maintainer should confirm: the verdicts with their
    evidence, the procedure fallbacks, and each section's own `confirm` lines. An item in `confirmed` (name ->
    (value, note); `decisions.CONFIRMED` by default) at the value the data gives now is listed as confirmed instead;
    at another value it stays to confirm, naming the value that was confirmed."""
    confirmed = CONFIRMED if confirmed is None else confirmed
    consts: list[Constant] = [c for s in sections for c in s.constants]
    table = pd.DataFrame([dict(name=c.name, value=_fmt(c.value), unit=c.unit, n=c.n_events, status=c.status) for c in consts])
    todo, done = [], []
    for c in consts:
        if c.status not in ("verdict", "procedure_fallback"):
            continue
        line = (f"- `{c.name}` = **{c.value}** (n = {c.n_events}): {c.method}" if c.status == "verdict" else
                f"- `{c.name}` = {_fmt(c.value)} {c.unit}: not measured, the procedure value stands ({c.method}).")
        if c.name in confirmed:
            value, note = confirmed[c.name]
            if _same(value, c.value):
                done.append(f"- `{c.name}` = **{_fmt(c.value)}**: {note}")
                continue
            line += f" (was confirmed as {_fmt(value)}, the data now gives {_fmt(c.value)})"
        todo.append(line)
    todo += [f"- {line}" for s in sections for line in s.confirm]
    return "\n".join(["## Summary", "", md_table(table), "### For Jay to confirm", "", *(todo or ["_nothing_"]), "",
                      f"### Confirmed by Jay ({decided})", "", *(done or ["_nothing_"]), ""])


def write_outputs(ctx: Context, sections: list[Section], argv: list[str], confirmed: dict | None = None,
                  decided: str = DECIDED) -> dict[str, Path]:
    """Join the sections into report.md and constants.csv under `ctx.out`."""
    write_constants([c for s in sections for c in s.constants], ctx.out / "constants.csv")
    cmd = " ".join(["python -m fridge_twin.actuators", *argv])
    head = ["# Actuator characterization (#4)", "",
            f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `{cmd}`. "
            "Train loads only (L06, L07); L08 and the test split are never read.", ""]
    parts = [summary(sections, confirmed, decided)] + [f"## {s.title}\n\n{s.body}" for s in sections]
    (ctx.out / "report.md").write_text("\n".join(head) + "\n" + "\n".join(parts))
    return {"constants": ctx.out / "constants.csv", "report": ctx.out / "report.md"}
