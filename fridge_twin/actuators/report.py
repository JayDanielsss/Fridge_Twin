"""report.md and constants.csv: joins the sections of the characterization steps.

Each step module owns a `*_section(ctx) -> Section` (it computes, writes its own tables and plots into
`ctx.out`, and returns its Markdown and constants). `__main__.STEPS` lists them; nothing here changes when a
step is added.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from . import Context, Section
from .constants import write_constants


def write_outputs(ctx: Context, sections: list[Section], argv: list[str]) -> dict[str, Path]:
    """Join the sections into report.md and constants.csv under `ctx.out`."""
    write_constants([c for s in sections for c in s.constants], ctx.out / "constants.csv")
    cmd = " ".join(["python -m fridge_twin.actuators", *argv])
    head = ["# Actuator characterization (#4)", "",
            f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `{cmd}`. "
            "Train loads only (L06, L07); L08 and the test split are never read.", ""]
    parts = [f"## {s.title}\n\n{s.body}" for s in sections]
    (ctx.out / "report.md").write_text("\n".join(head) + "\n" + "\n".join(parts))
    return {"constants": ctx.out / "constants.csv", "report": ctx.out / "report.md"}
