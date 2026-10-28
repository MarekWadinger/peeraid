# Trigger by budget: pre-statement (written and committed BEFORE any run)

Why: Reviewer 2 (round 2) asks where the 3-day trigger overtakes the 1-day trigger as a function of the false-alarm budget, and whether the papatheou/cambron competitors are one-day triggers. **Post hoc and exploratory: Hill of Towie 2016-2024, Penmanshiel and Kelmarsh were all seen before. The withheld 2025 year is read only through the stored run `results/withheld_hot2025/...`; no sealed data are loaded. No library code changes. Method frozen (option A, `research/results/option_b.md`).**

## 1. Operating curves

- Fleets: Hill of Towie (v6 folds, as `review_wind`), Penmanshiel, Kelmarsh; pooled = the three together.
- Alarm: option A outage alarm, rolling 90-day baseline, d_small 0.05, n 7, groups "string". Two variants through the same `review_core.Sim.episodes`: on-delay 1 (opens on the first valid day with x < -d_big) and on-delay 3 (opens on the 3rd consecutive valid day with x < -d_big; the `ours_3d` variant of `review_wind`, analysis B). Both close on the first valid day with x >= -d_big.
- Sweep: d_big over the grid of `results/review/I_operating_curve.csv` (60 points log-spaced 0.06 to 3.0, plus 0.5 and 1.0; the grid already reaches 3.0).
- Per point and scope: exempt false alarms per turbine-year, recall (share of labelled fault episodes detected by a new opening in [onset, end + 2 days]), precision (true openings / (true + exempt false openings), as the harness `precision` metric; if absent, not reported). Harness, labels, exempt convention as `review_wind`.
- Competitors at published settings (no re-tuning), read from stored runs: `rule_xy` (3-day major), `peers_leloux` (3-day), `leloux_pub` (1-day), `v2021`, `papatheou_evs`, `cambron_ewma`, `skomedal_pub`: false alarms per turbine-year and recall per farm and pooled.
- Statistics: no bootstrap (single deterministic run per point; counts of faults are printed with every recall: 184 / 81 / 28, pooled 293). Per-farm recall on 28 (Kelmarsh) or 81 faults is coarse; differences of a few faults are not evidence.
- Crossover: on a common grid of 400 log-spaced false rates inside the range both curves cover, recall of each curve is linearly interpolated in log10(false rate). Crossover = the smallest rate Fx such that recall_3d > recall_1d for every grid rate >= Fx; "none" if the 3-day curve is not above at the top of the range. I also report the lowest rate at which 3-day exceeds 1-day anywhere. Pooled and per farm.
- Budgets 0.04, 0.5, 1, 2.16, 3.3 per turbine-year: recall of both curves by the same interpolation (labelled "interpolated"); "outside" if the budget lies outside the curve's range.

## How results will be read

Descriptive only. "3-day overtakes 1-day above Fx" is reported as an observation on seen data; a difference below 0.02 recall, or fewer than 3 faults, is called a tie. If the curves cross more than once or never, I say so. The figure and CSVs are built from `results/trigger_budget/` only.

## 2. Withheld cluster check

From the stored `withheld_hot2025` run, per-episode tables: list the labelled episodes with onset 2025-10-03..2025-10-06 (count, turbines, onset dates) and state whether "nine faults began on the same day (3 October)" is exact.

## 3. Competitor triggers

Read the code of `papatheou_evs` and `cambron_ewma` (experiments and src ports) and state whether the alarm decision is per-day (one-day trigger) or has EWMA / on-delay memory.
