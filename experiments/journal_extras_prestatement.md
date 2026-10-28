# Journal extras: pre-statement (written and committed BEFORE any run)

Status: exploratory, post-hoc, added 2026-10-28 at the author's request. All main results were already seen. Nothing is
tuned; both additions are descriptive. The method is frozen as option A (outage type on the rolling 90-day baseline,
persistent type on the frozen baseline, `clip_quantile=None`, `off_delay=1`; `research/results/option_b.md` "Frozen
settings", `research/results/FINAL_EXPERIMENT.md`). No claim is tested; neither addition has a pass/fail rule. The
withheld Hill of Towie 2025 data are not read. SolarEdge data (`data/se_daily.json`) are processed locally only.

## 1. Operating curve of the outage alarm (wind)

- Experiment `journal_op_curve` (wraps the `types_wind_split` / `types_wind` harness unchanged: same folds, same
  `simple_bench._metrics`, same exempt false-alarm convention and episode recall as `split_baselines`).
- Fleets: Hill of Towie (v6 fold, history = first year), Penmanshiel, Kelmarsh. Seed 0 (deterministic).
- Alarm: `unit_alarm_episodes` with `outage_baseline="rolling"`, `window=90`, `d_small=0.05`, `n=7`, groups "string",
  outage type only (the persistent type is not scored here, n/a).
- Grid of the outage cut `d_big`: 25 log-spaced values from 0.06 to 1.5 (`numpy.geomspace(0.06, 1.5, 25)`) plus the
  published 0.5 as a 26th point (so the published point is exactly on the curve). No other point is added or dropped.
- Per grid point and fleet, and pooled over the three fleets (pooled as in `types_summarise._pooled_wind`): false alarms
  per turbine-year (exempt: not inside a labelled fault window nor a commanded / grid / environment / unavailable stop,
  2 grace days), recall (episodes detected / episodes), precision ((openings - false) / openings; raw false, as in the
  `precision` column of `split_baselines/wind.csv`), median detection delay (days, detected episodes), number of
  openings.
- Reproduction check (must hold, else reported as a deviation): the point d_big = 0.5 reproduces the published D_split
  rows of `results/split_baselines/wind.csv` (Hill of Towie recall 0.8152, 3.491 false alarms per turbine-year;
  pooled 0.8328, 2.315).
- Sanity check reported: the curve's recall at the false-alarm counts of the competitors' published settings
  (rule_xy, Leloux, 2021 method), by log-linear interpolation between grid points, against the bisection-matched
  recall in `results/split_baselines/wind.csv` (mode matched). Differences are expected to be small but not zero (grid
  against bisection); reported as they come out.
- Competitor points in the figure: `results/split_baselines/wind.csv` (variant D_split, mode published) and
  `results/eswa2024_reference/wind_published.csv` (safeband, safeband_deficit), pooled. Dashed verticals at 0.5, 3.3
  and 8 turbine-years^-1 (our budget ladder, `FINAL_EXPERIMENT.md` G1; ours, not a standard).
- Outputs: `results/journal_extras/operating_curve.csv`, `scripts/fig_operating_curve.py`.

## 2. SolarEdge case study with the final method

- Experiment `journal_case_final`, same harness as `v6_case` (`case_core.real_fold`, 60 history rows, the rest
  monitored, causal, 152 modules): competitors rule_xy, peers_leloux, ali_peer_index and the 2021 method (v2021,
  KNN, c0 0.0046, k 3) exactly as in `v6_case`, summarised by `case_core.summarise` with the same story module 1.6.7,
  hot strings 1.3 / 1.5, cluster_min 3.
- Ours (frozen option A, fixed settings above, d_big 0.5, d_small 0.05, n 7, window 90 (the 60-row history is shorter
  than the window; the warm-up is the whole history as in `v6_case`)): types
  - outage and persistent: unit alarms; the union of their alarm days per module forms the module's tickets;
  - fleet-wide folding (`fleet_wide_events`, share 0.3, groups "string"): unit openings that fall on a string-event day
    are folded. The headline row "ours" counts the unfolded unit openings; folded openings and the number of group
    events are reported in separate columns. A second row "ours_unfolded" counts all unit openings without folding;
  - slow-loss report: report lines per complete calendar month (shift below -0.03), counted separately, not alarms;
  - data alarm: `data_alarms` openings in the monitored window, counted separately.
- Reported per method: openings per unit-year, modules alarmed, worst day, worst week, module 1.6.7 first alarm date,
  alarm days and rank (as `case_core.summarise`); for ours also counts per alarm type, folded openings, events, report
  lines and data alarms, and the 1.6.7 openings by type.
- Unlabelled: descriptive only, no accuracy claim, no tuning on this fleet. Reference dates for the figure: 2021-08-16
  (7-day median of module / string median first below 0.97, `case_study.md`) and the 2021 paper's "5 Aug" in-sample
  date.
- Outputs: `results/journal_extras/case_final.csv`, `scripts/fig_case_timeline.py` (reads only the summary CSVs).

## Process

Runs via `make experiment EXP=<name>` from a clean tree (`git_dirty` false); results summarised by
`experiments/journal_extras_summarise.py`; note `research/results/journal_extras.md`; row in `research/AI_USE.md`.
Deviations from this statement are listed in the note.
