# Review 27 pre-statement: prospective matching (P1) and threshold selection inside the bootstrap (P2)

Written and committed before the first run. Both analyses are **post hoc and exploratory** on the three development wind
farms (Hill of Towie 2016-2024, Penmanshiel, Kelmarsh; 293 stops, 24 h floor), loaded exactly as `review26_r1` (same folds,
same harness, exemption, credit window and methods). The withheld Hill of Towie 2025 year is not loaded. The library is
unchanged.

Question source: external reviewer (ChatGPT, report D, 2026-11-02): "the matched comparisons are retrospective" and "the
bootstrap intervals are conditional on the tuned thresholds; re-tuning per draw was done only for the withheld year".

## Shared grid

For each farm and each method, the single parameter runs over a grid of 61 log-spaced values on the `review26_r1` bracket:
ours 1 d and ours 3 d, outage cut in [0.06, 1.5] (`review_core.Sim.episodes`, on-delay 1 or 3); duration rule
(`rule_xy`, factor in [0.03, 1.0]); per-test peer rule (Leloux 1 d, k in [0.3, 8.0]). At each grid value the run keeps every
monitored-window opening (unit, month, exempt-false flag) and every labelled stop's detection (unit, month, detected), so
that counts and recall can be formed for any set of turbines, months or years. Grid values ascend from most to least
sensitive; "closest to a target" ties to the more sensitive value.

## P1. Prospective matching

For each farm and each pair of consecutive kept years (y, y + 1), a year kept when its turbine-years are at least half the
farm's turbines (as `budget_forward`), every method's parameter is set on year y to the grid value whose year-y count is
closest to the target, and kept for year y + 1, where recall and count are scored. Targets: 2.2 exempt false alarms per
turbine-year, and, label-free, 2.0 openings per turbine-year. Pooled over all scored farm-years (each scored year once).

Reported: pooled recall of each method in the scored years, its realised count per turbine-year there, and paired pooled
differences ours 1 d - ours 3 d, ours 1 d - duration rule, ours 1 d - Leloux 1 d, with 95 % intervals from the paired two-way
unit x calendar-month bootstrap over the scored years (2000 draws, `blockboot.stratified_counts`, seeds 0 / 1, strata = farm),
parameters held at their year-y values.

**Reading (fixed now).** "The ranking holds prospectively" if, at 2.2 exempt false alarms, ours 1 d - ours 3 d > 0 AND
ours 1 d - duration rule > 0, both with the interval excluding 0. Ours 1 d - Leloux 1 d is reported either way. The label-free
target is reported either way.

## P2. Threshold selection inside the bootstrap

The development comparisons of `review26_r1` (symmetric design: every method tuned per farm to a common budget) are repeated
with the tuning **inside each bootstrap draw**: in each of 2000 draws (same two-way scheme, seeds 0 / 1), each method's grid
value is chosen per farm so that its weighted count is closest to the budget times the draw's weighted turbine-years, and
recall is the draw's weighted recall at that value, pooled over the farms. Budgets: 0.5, 1.0, 2.2, 3.3 exempt false alarms per
turbine-year and 2 openings per turbine-year. Pairs: ours 1 d - ours 3 d, ours 1 d - duration rule, ours 1 d - Leloux 1 d.
For comparison, the same draws with the grid value fixed at its full-data choice (conditional intervals, as in the paper).

**Reading (fixed now).** "Threshold selection does not change the conclusions" if every pair and budget has the same verdict
(interval above 0, below 0, or containing 0) with and without re-tuning. Any change of verdict is reported.

## Not done

No change to the method, the folds, the labels or the competitors' ports. The withheld year is not loaded.
