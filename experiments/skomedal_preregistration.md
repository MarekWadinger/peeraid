# Skomedal-style baseline: pre-registration of the held-out run on P2

AI working note (`research/AI_USE.md`). Committed on 2026-10-21 **before** any run on P2; do not change it after
seeing results. Purpose: review R3 / opponent point 5 (`research/results/review_track_c.md`,
`research/results/opponent_track_c.md`): does a proper multi-year, seasonally adjusted, history-calibrated baseline
("our reading of `Skomedal2021SmallPowerLosses`") hold the false-ticket budget on held-out PV, and how does its power
compare with `conformal_peer`?

## Disclosure

- Design data: P1 = PVDAQ 9069 (history 2019, monitoring 2020), `experiments/skomedal_9069.toml`, seeds 0-9. On P1
  seed 0 (interactive, before the committed run) the first replay design (replay on the Phase-I-cleaned history,
  now the ablation `clean_replay`) gave 21 / 11 / 6.9 x B at B = 2 / 5 / 10; an untrimmed raw replay was infeasible
  (no h <= 2000 xi meets B = 2). The primary design below (raw replay, Phase-I periods trimmed) gave 2.0 / 1.4 / 1.1 x B
  on P1 seed 0. A full P1 run (seeds 0-9, code `4b373f3`, discarded as dirty only because these files were untracked)
  gave, median over seeds: `skomedal_replay` 2.16 / 1.40 / 1.12 x B, EWR 0.65 / 0.63 / 0.60 (conformal_peer
  0.30 / 0.24 / 0.18 x B, EWR 0.64 / 0.68 / 0.76; fleet_cusum 1.52 / 1.24 / 1.17 x B); `skomedal_strict` 0.53 per
  100 unit-months, EWR 0.38, and in some seeds no h <= 2000 xi gives zero replayed tickets (h = h_max, flagged
  `feasible = false`). It is re-run unchanged at the commit of this file as the design record. Nothing was tuned
  on these numbers.
- P2 data were looked at only label-free before this file: date range (2017-11-01..2025-12-31 in the loader;
  frame kept 2017-11-01..2023-12-31) and the number of history days with >= 3 inverters (408 of 426).
  No detector has been run on 2017-2023 (E12-E15 used 2024-2025; Direction 3 ran conformal_peer, rule_xy and
  daily_z on 2017-2023 with a 60-day history, `results/budget_2107_s*`; I have not read those results).

## Frozen design (code: `experiments/skomedal_baseline.py` at the commit of this file)

Fleet P2: PVDAQ 2107, 24 inverters, one peer group, `load_pvdaq_2107()` cut to 2017-11-01..2023-12-31 **before**
masking; E12 H2a masking (zero_share 0.01, low_ratio 0.8, low_days 14), then `inject_pv_episodes` (faulty share
0.04 = one inverter per seed). History = 2017-11-01..2018-12-31 (14 months, > 1 year; the injected episodes with
onset in it contaminate it and are not scored); monitoring = 2019-01-01..2023-12-31 (5 years), no recalibration.
Seeds 0-49 (one episode per seed; seeds 0-9 = the common-protocol subset, reported separately).

Skomedal-style method (module docstring, deviations DEV-1..DEV-5): relative yield to the group median (eq. 1) on
daily energy with the shared low-energy gate in place of the intraday clear-sky filter; per-unit robust annual
Fourier profile (2 harmonics, history only) in place of STL (STL needs >= 2 periods, statsmodels absent, and
whole-series STL is not causal); Phase-I cleaning eqs. 8-9 (31-day moving medians, 3 xi' outliers, P75 - 2 xi'
periods), profile refitted on the in-control days; CUSUM median (x_0 = median, xi = MAD of in-control z), alarm
while C < -h xi, C floored at -1.25 h xi. (k, h) per seed and B from the history only: h_k = the smallest h (grid
0.1..2000 xi, 600 log steps) whose replayed false-ticket rate on the raw history (tickets touching an eq.-9
out-of-control period presumed true; those days not exposure) is <= B; k in {0.25, 0.5, 1, 1.5, 2, 3, 5} by the
paper's lexicographic rule on synthetic step faults delta x xi (smallest delta with < 10 % undetected within the
history, then the smallest ADT, then the smaller k).

Methods:
- **`skomedal_replay`** (primary, budget B);
- `skomedal_strict` (h for zero replayed tickets, the surrogate of the paper's "< 1 % of units in 10 years";
  budget-free; secondary);
- `skomedal_noseason` (SC = 0; ablation), `skomedal_clean_replay` (replay on cleaned days; ablation);
- baselines at their label-free defaults: `conformal_peer` (alpha = B / (100 DAYS_PER_MONTH), W = 127 / 51 / 30),
  `rule_xy` (x = 0.2), E15 `daily_z` (k = -Phi^-1(alpha), n = 3), `fleet_cusum` (E11 headline,
  `calibrate_threshold(trim="fleet")` on the same 14-month history).

Budgets B in {2, 5, 10} false tickets per 100 unit-months. Scoring = E12 `_score` (lag 2 d, grace 2 d).

## Metrics

Per method and B: false tickets per 100 unit-months / B over 2019-2023 (median over seeds; pooled with exact Poisson
95 % CI); per calendar year and per calendar month (median-over-seeds count); EWR (mean over seeds of the per-seed
EWR, seeds with a scored episode); recall (detected / scored, pooled); TTD median / P90 and share <= 7 d over
detected episodes.

## Decision rule

A method **holds the budget at B** iff all three hold:
1. whole monitoring period: median over seeds of realised/B <= 1.5;
2. every calendar year 2019-2023: the median-over-seeds false count <= the (1 - 0.05/5) quantile of
   Poisson(B x unit-months of that year / 100);
3. every calendar month: the median-over-seeds false count <= the (1 - 0.05/n_months) quantile of
   Poisson(B x unit-months of that month / 100).

(2-3 ask that no year or month be distinguishable, at 5 % familywise, from an ideal detector at exactly rate B. The
literal E13 rule "no month > 3 x B" is reported too, but with N = 24 a month at 3 x B is 1.7 / 4.3 / 8.6 tickets, so an
exact-rate Poisson detector fails it in most 60-month runs at B <= 5; it is not decisive.)

Verdict on R3:
- **Skomedal-style holds** if `skomedal_replay` holds the budget at every B in {2, 5, 10}; otherwise it **fails**
  (at the B where it does not hold).
- Power: seed-paired dEWR(`skomedal_replay` - X) for X in {conformal_peer, fleet_cusum, rule_xy, daily_z}, seeds with
  a scored episode, 95 % percentile bootstrap of the mean (10 000 resamples, `default_rng(0)`). "Skomedal-style more
  powerful than X at B" iff the interval lies above 0; "less powerful" iff below; otherwise unresolved.
- Combined reading (for `research/results/skomedal.md`): if it holds at every B and is not less powerful than
  conformal_peer at any B, C2 ("history calibration does not transfer") is refuted for a proper baseline on P2; if
  it fails at some B, C2 survives against this baseline at those B.

## Prediction (written before the run)

From P1: a one-year in-sample replay does not see the year-to-year drift of relative yield (Skomedal's own "small,
non-constant trend"); over 5 unrecalibrated years the drift accumulates, so I expect `skomedal_replay` to exceed
1.5 x B at B = 2 and to fail the per-year rule in the later years; `skomedal_strict` to stay under B with lower
recall; power at B >= 5 comparable to or above conformal_peer (CUSUM accumulates small deficits).
