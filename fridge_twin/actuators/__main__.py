"""Characterize the fridge's actuators from train data (L06 + L07 only): valve speeds (#31), interlocks (#26), event lags (#27), the GV-bypass PID (#28), separator priming (#29).

    python -m fridge_twin.actuators                       # -> outputs/actuators/constants.csv, report.md, ...
    python -m fridge_twin.actuators --out /tmp/act        # elsewhere
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .. import sources as S
from . import Context, train_windows
from .interlocks import interlock_section
from .lags import lag_section
from .pid import pid_section
from .priming import priming_section
from .report import write_outputs
from .speeds import valve_speed_section

REPO = Path(__file__).resolve().parents[2]

# Each step is `step(ctx) -> Section` (`Section` lives in the package `__init__`). Later modules add theirs here.
STEPS = [valve_speed_section, interlock_section, lag_section, pid_section, priming_section]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="python -m fridge_twin.actuators", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="Data_Analaysis folder (default: FRIDGE_TWIN_DATA or ../Data_Analaysis)")
    ap.add_argument("--dataset", default=str(REPO / "outputs" / "dataset"), help="folder with train.parquet (#2)")
    ap.add_argument("--labels", default=str(REPO / "outputs" / "labels"), help="folder with the #3 labels")
    ap.add_argument("--out", default=str(REPO / "outputs" / "actuators"))
    args = ap.parse_args(argv)

    root = S.data_root(args.data_root)
    ctx = Context(root=root, dataset=Path(args.dataset), labels=Path(args.labels), out=Path(args.out),
                  windows=train_windows(root))
    ctx.out.mkdir(parents=True, exist_ok=True)
    sections = [step(ctx) for step in STEPS]
    paths = write_outputs(ctx, sections, argv)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
