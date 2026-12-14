This project is an attempt to create a digital twin of the polarized target fridge for spinquest. The action space is the Run Valve, Gate Valve, Magnet Bypass, QT_fill, Separator Set Point, Pump_Stack Control. 
The observation space is the pressure sensors, tempterature sensors, level sensors, and flow sensors. 

This project will be broken up into phases. 
The first phase is to make a surrogate for filling the fridge. 

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

The tools read the sibling `../Data_Analaysis` project (1-minute store, timeline, studies, logbooks) read-only.
Point elsewhere with `--data-root` or `FRIDGE_TWIN_DATA`.

## Fill labels (phase 1, issue #1)

```bash
.venv/bin/python -m fridge_twin.labels                 # loads L06-L08 -> outputs/labels/
.venv/bin/python -m fridge_twin.labels --ask-rag       # also ask the ELOG RAG about ambiguous cases (cached)
.venv/bin/python -m fridge_twin.labels --plots         # also write review plots -> outputs/labels/plots/
.venv/bin/python -m fridge_twin.labels --plots-only F047 B04   # redraw just these close-ups
.venv/bin/python -m fridge_twin.labels.review --todo   # interactive review: fix times, confirm, note
.venv/bin/python -m fridge_twin.labels.window F001 --start -10m --end 20:40   # one plot with a proposed range
```

Writes `fills.csv`, `non_fills.csv`, `boiloff.csv`, `episodes.csv`, `exclusions.csv`, `logbook_mentions.csv`,
`needs_confirmation.csv` and `report.md` (counts per load and type, checks, method). Quench times used to cut
episodes are in `fridge_twin/labels/quenches.csv`.

The review plots (`plots/index.md`) show one 24 h plot per day and one close-up per fill, boil-off interval,
non-fill opening and unmatched logbook mention, with the logbook lines printed under each close-up. Record
verdicts in `plots/review.csv` (`verdict` ok / wrong / unsure / exclude, `note`, corrected `new_start` / `new_end`,
relabelled `new_kind`);
regenerating keeps them.

`labels.review` opens a window that steps through the events (filters: `--todo`, `--flagged`,
`--category fill|boiloff|non_fill|mention`, or ids) and saves to `review.csv` as you go: left/right click sets the
new start/end, `[ ]` `{ }` nudge them by a minute, `1`/`2`/`3` give the verdict ok/wrong/unsure and move on, `4` (or `x`)
marks the event *exclude* (drop it from the labels), `r` resets the times, `Esc` closes (matplotlib's `q` and
log-scale keys are off in this window);
the "relabel as" list on the right changes the event's kind (fill type and mode, boil-off, or a non-fill kind); a note box and a go-to box sit under the plot.
Moving the start of an unmatched logbook mention past its minute moves its end along. Anything that cannot be saved
(e.g. a start after the end), and bad values read back from `review.csv`, are shown in red under the status line.
For events flagged "needs confirmation", the RAG question and its cached answer are shown under the plot.
A "Label definitions" window pops up next to it (and comes back with `d` or its button): what each id letter means
(F fill, N non-fill valve opening, B boil-off cooling, M logbook mention, E episode; N001 is the first non-fill) and a
definition of every label kind, with the detector's thresholds. The window lays itself out in points on every resize,
so no text overlaps at any window size (checked by `review.overlapping_texts` in the tests).

`labels.window` is the command-line side of the same review: it draws one event (or any `--from`/`--to` window)
into `plots/adjust/` with a proposed `--start`/`--end`, prints why the event is flagged (RAG question and answer),
and with `--save` writes to `review.csv` everything the window can: `--start`/`--end`, `--reset-times`,
`--kind`/`--clear-kind`, `--note`, `--verdict ok|wrong|unsure|exclude`, `--clear-verdict`.

## Episode dataset (phase 1, issue #2)

```bash
.venv/bin/python -m fridge_twin.dataset                # L06-L08 -> outputs/dataset/
.venv/bin/python -m fridge_twin.dataset --loads L07 --out /tmp/l07   # quick partial build
.venv/bin/python -m fridge_twin.dataset --ask-rag      # also ask the ELOG RAG the set-point / nose-probe questions (cached)
```

Writes `train.parquet` (L06 + L07) and `test.parquet` (L08): every minute of each load, US Central, with
column groups `act__` (actions), `ctx__` (replayed context), `obs__` (candidate observations), `der__` (derived from them, e.g. bath temperature; never an observation), `phys__`
(polarization, TE periods, Cernox) and `lbl__` (fills, episodes, mode from #1). Also `columns.csv` (units and
sources), `setpoint_segments.csv` (inferred GV-bypass mode, pressure set point and temperature setpoint, with
confidence), `plots/setpoint_<load>.png` and `data_card.md` (counts per split, minutes per mode, how often each
label fires in train and test, label parameters, missing data, known bad channels). The set-point columns are
not causal: labels only, never observations (`columns.csv` flags them in `non_causal`; drop them from any model input). Real-data tests build into pytest's tmp dir, never `outputs/`.

## Observation selection (phase 1, issue #3)

```bash
.venv/bin/python -m fridge_twin.obs_select                        # outputs/dataset/train.parquet -> outputs/obs_select/
.venv/bin/python -m fridge_twin.obs_select --corr-threshold 0.9   # coarser clusters
```

Reads only `train.parquet` (L06 + L07; the test split is never opened), keeps hold-mode episode minutes and fill
minutes, and clusters the candidate channels on max(|Pearson|, |Spearman|). It keeps one channel per cluster:
must-keeps first, then the rank in `fridge_twin/obs_select/priority.csv`, then the highest PCA loading. PCA only
describes the redundancy; PC scores are never observations. Writes `selection.csv`
(`channel, cluster_id, kept, reason, max_abs_corr_with, corr_value, top_pc_loading`), `loadings.csv`,
`redundancy_checks.csv`, `scree.png`, `dendrogram.png`, `report.md` and `adr-0003-draft.md`.

## Actuators (phase 1, issue #4)

```bash
.venv/bin/python -m fridge_twin.actuators                  # train data -> outputs/actuators/
.venv/bin/python -m fridge_twin.actuators --out /tmp/act   # elsewhere (also --dataset, --labels, --data-root)
```

Measures what the fridge's actuators do, from train data only (L06 + L07 raw `cryo_control` days and
`train.parquet`; L08 and `test.parquet` are never read): valve speeds and command delay, the interlocks
(verdict `enabled` / `disabled` / `unknown` from the data), event lags and milestones, the GV-bypass PID as an
ideal tracker (rise and settling time, valve limits; the sawtooth and the instability episodes are documented as a
gap, not emulated), and separator priming (a procedure value where the data cannot identify a knee).

Writes `constants.csv` (`name, value, unit, n_events, spread, method, status`; `status` is `measured`, `verdict`,
`procedure_fallback`, `not_enough_data` or `default`, and nothing is `measured` below 3 events), `valve_moves.csv`,
`closes.csv` (interlock evidence), `events.csv`, `lag_matrix.csv`, `milestones.csv`, `pid_steps.csv`,
`pid_sawtooth.csv`, `priming.csv`, `plots/` and `report.md`. The report opens with a table of every constant and a
"For Jay to confirm" list (interlock verdicts with their evidence, PID instability episodes, priming fallbacks).
The environment (#5) reads `constants.csv` with `fridge_twin.actuators.constants.read_constants(path)`.

### constants.csv contract

`read_constants` returns `{name: value}`; the type of the value follows the `status`:

| status | value | read back as |
|---|---|---|
| `measured` | a finite number | `float` |
| `procedure_fallback` | the procedure value, a finite number | `float` |
| `not_enough_data` | blank, always | `None` |
| `verdict` | `enabled` / `disabled` / `unknown`; for `interlock_fill_timer_resets_on_command` `yes` / `no` / `unknown` | `str` |
| `default` | `on` / `off` | `str` |

Units are `turns`, `turns/s`, `s`, `min`, or blank for words. `n_events` is what the number was measured from and
differs per row (moves, GV-bypass runs, fills, closes, steps, segments); `fridge_twin/actuators/constants.py` lists it
row by row. `Constant` rejects anything outside these sets, so a file that loads is a file that follows the contract.
`prime_fills_*` counts are not constants; they are in the report and `priming.csv`.

## Files needed before running the environment

The environment reads generated files, and `outputs/` is gitignored, so a fresh clone has none of them. Build them
in this order, on a machine that has the source data (`../Data_Analaysis`):

```bash
.venv/bin/python -m fridge_twin.labels        # 1. outputs/labels/        (fills.csv, non_fills.csv, ...)
.venv/bin/python -m fridge_twin.dataset       # 2. outputs/dataset/       (train.parquet, setpoint_segments.csv, ...)
.venv/bin/python -m fridge_twin.obs_select    # 3. outputs/obs_select/    (selection.csv, ...)
.venv/bin/python -m fridge_twin.actuators     # 4. outputs/actuators/     (constants.csv, ...)
```

Each step reads the one before it. How generated inputs reach a fresh clone without the 2024 data is open: see #25.
