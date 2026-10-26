# ESWA 2024 reference row (safeband / AID): pre-statement (written and committed BEFORE any run)

Status: **post-hoc reference row**, added 2026-10-26 at the author's request after all main results (g.1 to g.7, the withheld Hill of Towie 2025 run) were seen. It is a reference row, like the 2021 method, not a competitor: it is the author's own earlier method (`wadinger2024adaptable`, `research/baselines.md` entry 13). Nothing is tuned. No score of this row has been seen when this file is committed.

## Question

Where does the author's published safeband / AID setting, applied to a unit's own daily energy, sit against our frozen option A outage alarm on the same fleets, labels, counting and injections?

## The row

- Method: safeband `GaussianScorer` over a `Rolling(Gaussian)`, q = 0.99735 (3 sigma), grace 20 learned samples, protected update (a flagged sample is not learned), change-point re-basing with t_a = round(t_e / 4). Implemented by `jam_engine.SbEngine` (vectorised port; the repo test `tests/test_jam_core.py::test_sb_engine_matches_the_safeband_package_when_installed` compares it with safeband commit 018038ac).
- Window t_e = 30 learned days. **This is not a published value**: the paper's window is application-specific and has no universal default. 30 is the value of every earlier safeband run in this repo (`research/directions/temporal_safeband.md`, jam `safeband_pub`). It is fixed here, no other t_e is run.
- Input: the unit's OWN daily energy (`Values`, the published input: one system, its own signal, no peers, no peer residual, no cross-unit statistic). Missing days are skipped (not learned, not scored, no alarm).
- History: the first year (wind: `hist_end` of the v6 fold; PV: the first 365 days) runs through the engine (learning, no alarms counted); then forward only, causal, one day at a time.
- Alarm opening and closing as the library does at n = 1: a day is an alarm day when the scorer flags it; an alarm opens on the first flagged day and closes on the first unflagged valid day (a run of flagged days is one alarm; no hold, no n > 1).
- Two flag conventions, both fixed now and both reported, no selection afterwards:
  - `safeband` (primary, as published): two-sided, the library's own flag (outside [mu - 3 sigma, mu + 3 sigma]).
  - `safeband_deficit`: only flags below mu, as every earlier safeband row in this repo (jam `safeband_pub`). Reported because faults are losses and an upper-tail flag cannot be a fault in these labels.
- The innovation floor (0.1 x fleet median history robust sigma) only scales the innovation and does not enter the flag, except that a degenerate (zero-variance) window flags any deviation, as in `SbEngine`.

## Fleets, labels, counting, harness (identical to frozen option A)

- Wind: Hill of Towie (2016 to 2024, one fleet), Penmanshiel, Kelmarsh; v6 folds, operator status-log labels, exempt counting, false alarms per turbine-year, recall = an alarm opens in [onset, end + 2 days], precision = openings inside a labelled fault over all openings, delay median and P90. Harness: `types_wind_opta` (`research/results/FINAL_EXPERIMENT.md` g.3, g.4; stored run `types_wind_opta/20261025T150001Z-9e4e225`).
- PV: injected faults on PVDAQ 9069 and 7333, seeds 0 to 19, same injections as `types_pv_opta` (steps, ramps, outages), same eligible units; clean-fleet openings counted on the fault-free fleet follow-up. Harness: `types_pv_opta`.
- Not used: CARE, the SolarEdge case study, the withheld Hill of Towie 2025 data. The directory `data/external/heldout_hot_2025` is not linked into the worktree and is not touched.
- Our side is the frozen option A outage alarm (`optA`, d_big 0.5, window 90, n 7), unchanged.

## Outputs

(a) Published-settings metrics of the row, per wind fleet, pooled wind, and PV (both fleets): false alarms per unit-year (exempt, wind; clean-fleet openings per unit-year, PV), recall, precision, delay median and P90.

(b) Recall of our frozen option A outage alarm at this row's false-alarm count versus this row, exactly as for the 2021 reference row:
- Wind: d_big found by log bisection on (0.06, 1.5) so that our exempt false-alarm count equals the row's on each fleet; a fleet whose match does not reach the count is "not comparable" and dropped from that comparison. Pooled and per fleet, unit x calendar-month paired two-way block bootstrap, 2000 draws, seed 0 (`v6_summarise._boot`), 95 % percentile interval, difference = ours minus the row.
- PV: by fault type (outage, persistent type on steps) at matched clean-fleet openings per fleet, as in `split_baselines`; per-seed recall, mean and standard deviation over the 20 seeds, difference with a t interval over seeds. The slow-loss report on ramps is shown only in the published table, as before.
- No Holm correction (reference row, like 2021). The conclusion is read from the numbers, not from a p-value.

## Checks stated now

- Our option A published rows in this run must reproduce the stored option A run (same false-alarm counts and recall per wind fleet); if not, that is reported, not hidden.
- The injected PV faults in the reference run must equal those of the types_pv_opta run (asserted).
- The safeband package is not importable in the project environment (river 0.22 is needed). The port is run as is; the package comparison test is run in a scratch environment on synthetic data only (no fleet score) and its result is reported.

## Deviations from the harness

None planned. `types_wind` scores competitors through one function; this experiment replaces only the competitor alarm source (the row above) and keeps scoring, matching and bootstrap code unchanged.

## Expectation (stated now)

The row is built for one system with its own signals; on a fleet of wind turbines whose daily energy follows the wind, a 3 sigma band of the unit's own recent energy should raise many false alarms per turbine-year. I expect option A at that count to have the higher recall. This is not a claim about the 2024 paper's own application.
