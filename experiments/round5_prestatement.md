# Analysis plan: round 5 analyses M1 to M4

Taken word for word from the pre-statement of the working note for these analyses, committed on 2026-10-28 at 11:57
(+01:00), before their first run (`20261028T105826Z`, UTC). The analyses are post hoc and exploratory: every fleet and year had
been seen before. Links to working notes that are not in this repository are plain text.

Common definitions as in `review_round4.md`: a fault is detected by a NEW opening in [onset, end + 2 days]; "exempt false openings" are openings
outside a labelled fault window that do not touch an exempt stop; matching = log bisection of the cut over [0.06, 1.5], 24 steps, accept 0.8-1.25 times the target.

**M1. Trigger loss re-binned by the number of deficit days of each stop (pooled development farms).**
Setting: ours_1d and ours_3d (on-delay 1 and 3 valid days, rolling baseline, outage alarm), both matched to rule_xy's (`rule_xy`) exempt false count on each farm
(stored matches of `round4_dev`, the "B cost" setting of [`B_on_delay.csv`](../results/review/B_on_delay.csv)). Let c3 be the 3-day variant's matched cut on that farm. For each labelled fault (unit, onset, end)
the deficit-day count n_def = number of days d in [onset, end] (calendar days, inclusive) that are valid (x_roll not NaN, the baseline enabled, i.e. the same condition the alarm uses)
and have x_roll(d) < -c3, where x_roll = peer residual minus the unit's rolling 90-day baseline (`review_core.Sim.x`). Bins: n_def in {0, 1}, n_def = 2, n_def >= 3.
Outputs per bin: n faults, recall of ours_1d, recall of ours_3d, difference (1d minus 3d) with the bootstrap interval; pooled over the three farms (293 faults) and per farm.
Also the cross-tab of n_def bins against the calendar-day stop-length bins (2, 3-6, >= 7).
Expected reading: the loss concentrates in the 0-1 and 2 bins (point difference >= 0.3 in each, 3d recall near 0 in the 0-1 bin) and is small (|difference| < 0.1) for n_def >= 3.

**M2. Per-test peer rule `leloux_pub` (n = 1) at its published setting, wind.**
Source: the `leloux_pub|published` rows of the stored clean `round4_dev` run (same fold, alarms as [`B_on_delay.csv`](../results/review/B_on_delay.csv)). Columns as the paper's `wind_published_final` (built in
[`paper/tables.py`](../paper/tables.py) from [`results/split_baselines/wind.csv`](../results/split_baselines/wind.csv), pooled rule of `types_summarise._pooled_wind`): fa_per_unit_year = exempt false openings per turbine-year; recall =
detected / labelled faults; precision = (openings - raw false openings) / openings, i.e. the share of all openings inside a labelled fault window, exempt openings in the denominator;
delay median and P90 in data days over detected faults (pooled: over all detected faults of the three farms, `ttd >= 0`). Scopes: hot, penmanshiel, kelmarsh, pooled.
Output: `results/review/M2_leloux_pub_published.csv` (scope, fa_per_unit_year, recall, precision, delay_median, delay_p90, plus counts).
Expected reading: FA 2.67 / 1.61 / 1.78 / 2.22 and recall 0.77 / 0.79 / 0.93 / 0.79 (the values in [`B_on_delay.csv`](../results/review/B_on_delay.csv), hot / penmanshiel / kelmarsh / pooled).

**M3. Sub-classes of the 36 class-(iii) misses of [`L4_misses.csv`](../results/review/L4_misses.csv).**
Population: faults missed by ours_1d at rule_xy's exempt count (stored matched cut per farm, c1) and in class (iii) of L4 (no alarm open on the day before the onset, at least one
valid enabled day in [onset, end + 2 d], and x_roll >= -c1 on every valid day of [onset, end + 2 d]); expected 36 (21 / 13 / 2). Per day d: valid = x_roll not NaN and enabled
(as M1); removed = not valid (low-energy gate, invalid peer median, missing data, or baseline not yet enabled). s(d) = (1 + peer residual d) / (1 + b_roll(d)) is the unit's energy relative to
the peer median as a share of its usual relative level (b_roll = rolling baseline, `_simulate(...)[3]`); a valid day is *fully down* if s(d) < 0.10 and *partly down* otherwise. Each fault goes to the
first applicable class, in this order, with the stop window W = [onset, end]:
(c) b_roll at the onset day < -0.4 (the unit's baseline is already more than 40 % below its peers; if the onset day has no baseline value, the last valid baseline before it);
(a) not (c), and at least one day of W is removed, and no valid day of W is fully down (the remaining valid days are partly down);
(b) not (c), no day of W removed, and no valid day of W fully down (every day partly down);
(d) all others (including any fault with a fully down valid day that x_roll still did not flag, and faults with only removed days in W).
Order matters: (c) is tested first, then (a), (b), (d). Counts per farm and pooled; per class also the median min over W of s(d).
Expected reading: (a) and (b) together are the majority (>= 20 of 36), (c) is small (<= 6), (d) small (<= 6).

**M4. Causes of the nine Hill of Towie 2025 faults that start on 2025-10-03 (descriptive only; no verdict changes).**
Faults: T03, T05, T07, T10, T11, T14, T15, T16, T18, labelled episodes of `hill_of_towie_fault_labels(years=[2024, 2025])` with onset 2025-10-03 (loader of `withheld_hot2025.build_fold`, data already downloaded).
For each, the downtime run of `_hot_downtime` (ready-to-operate < 300 s in a 10-min period, runs merged across <= 1 h, longer than one day): start / end period, number of down periods, and the share of the run's
periods whose largest stop-cause timer is fault (`wtc_ScTurSto`), grid (`wtc_ScGrdSto`), environment (`wtc_ScEnvSto`), commanded (`wtc_ScComSto`) or none (all four zero; ties as the loader), plus the share of the summed
timer seconds per timer. The label rule uses the run total (timer with most seconds over the run). "Per day" reading: for each calendar day of the run the day-level dominant timer by seconds, and how many of the
run's days each timer wins. Other turbines: for each of the 12 turbines not among the nine, the number of 10-min periods on 2025-10-03 to 2025-10-06 with a grid or environment timer > 0 and whether it has a downtime run
(any class) touching those days with its class. Farm overall on the same four days: all 21 turbines x 4 days, periods with ready < 300 s by dominant timer, and the same for timer seconds.
Output: `results/review/M4_cluster_causes.csv`.
Question: are the nine label-rule fault stops, or would a grid / environment cause dominate if the rule were read per day?
Expected reading: no firm expectation. Weak prior, from the label rule only: the run-level class is fault for all nine by construction; whether grid / environment timers dominate on some days is unknown.
