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
```

Writes `fills.csv`, `non_fills.csv`, `boiloff.csv`, `episodes.csv`, `exclusions.csv`, `logbook_mentions.csv`,
`needs_confirmation.csv` and `report.md` (counts per load and type, checks, method). Quench times used to cut
episodes are in `fridge_twin/labels/quenches.csv`.

The review plots (`plots/index.md`) show one 24 h plot per day and one close-up per fill, boil-off interval,
non-fill opening and unmatched logbook mention, with the logbook lines printed under each close-up. Record
verdicts in `plots/review.csv`; regenerating keeps them.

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
