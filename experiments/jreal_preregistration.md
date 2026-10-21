# jreal pre-registration: real-label evaluation of fleet_monitor (J1 on Hill of Towie, J3, J7 wind / non-PV)

AI working note (`research/AI_USE.md`). Registered **before any held-out fleet was scored**. Code at registration:
commit `871af1cc05ab7f6f1da48911af15a64ac7cbcbcb` (frozen config in `experiments/jreal_core.py` `FM_FROZEN`). The design run that fixed it:
`results/jreal_design/20261021T134318Z-5f9d5ef` (commit 5f9d5ef, clean). An earlier design run on the first grid (without deep_priority, k_max 6/8/10;
`results/jreal_design/20261021T132246Z-4d91940`) was superseded when the coordinator added deep_priority; it selected
merge-evalue / fast_anchor and is kept as a record. Both grids use the same rule.

## Frozen configuration (one, applied unchanged to every evaluation fleet)

Selected by the fixed rule on Hill of Towie 2020-2024 (design data, 122 fault episodes): history 2020, one causal
pass 2021-2024, folds = calendar years, selection on 2021-2022 only, 2023-2024 reported. Rule: maximise mean fold
recall over B in {5, 10} subject to fold load <= 1.0 x B on every selection fold at both B (all tickets, deep ones
included); ties within 0.01 go to the simpler config (deep_priority off, split < merge-evalue < merge-min, fewer
channels, smaller k_max, smaller off_delay). Grid: scheme {split, merge-evalue, merge-min}, split weights {equal,
fast_heavy, fast_anchor, fast_only}, k_max {5, 6, 8}, off_delay {3, 7}, deep_priority {off, on}; 96 configs.

Result: `fleet_monitor(scheme="split", channels=("fast","yoy","anchor"), split=(0.5, 0.25, 0.25), k_max=5,
off_delay=3, deep_priority=False)` at the library defaults otherwise (k_min 2, k0 3, gain 0.5, n 3, warm start,
fast_window 30, slow_window 30, groups "string", low-energy gate on). 8 of 96 configs met the load constraint.

Secondary rows (not decisive): `fm_library` = all library defaults; `fm_deep` = frozen + deep_priority=True.

## Fleets, histories, labels

| name | data | scored episodes | history | role |
| --- | --- | --- | --- | --- |
| hot_ho | Hill of Towie 2016-2019, fault labels (84, 21 turbines) | onset >= 2017 | 2016 | J1, J3 (fleet 1) |
| 2107 | PVDAQ 2107 outage (objective) | onset >= 2018-11-01 | 2017-11..2018-10 | J3 (fleet 2), J7 PV |
| care_c2 | CARE C status >= 2 d (days with < 3 turbines NaN) | onset >= history end | first 120 days from the first day with >= 3 turbines | J3 (fleet 3) |
| care_c1, care_b2, care_b1 | CARE status variants | same rule | same rule | reported, not in J3 |
| 2107_silver | PVDAQ 2107 silver_partial (peer-ratio rule, circular) | | | sensitivity, never headline |
| lead | LEAD1.0 daily 2016, 200 buildings | | first 120 days | J7 breadth, B = 5 only, reported honestly |
| hot_design | Hill of Towie 2020-2024 | | 2020 | in-sample reference only |

**The three fleets of J3 (with >= 30 scored episodes): hot_ho, 2107, care_c2.** Why: hot_ho is the fault-class
downtime the criterion names and the only fresh held-out label set; 2107 outages are objective (zero output while the
fleet produces) and their labels were never used; CARE C >= 2 d is the largest CARE set after dropping the 1-day
episodes that a 3-day on-delay cannot catch (CARE B has 9 turbines and a median of 2 reporting, so it is not a fair
fleet). LEAD is excluded from the three: its labels are short and often site-wide, which a peer residual cancels by
construction; it is run for J7 only. Units without 30 valid history days are not monitored by any method and their
episodes are not scored (n_monitored is reported).

## Baselines (label-free, same causal pass, same peer residual), all on the monitored days

rule_xy (x = 0.2), peers_leloux (k = 3), daily_z (E15, k from B), conformal_peer (E12 window rule, smooth 7), raw_basic
(`ratecontrol.rate_control` on the daily robust z, ratectl_core defaults), v1_od7w (ratectl_robust, off-delay 7 +
warm start), skomedal (replay variant of skomedal_baseline, SkomedalSpec defaults), fm_fast (`fleet_monitor(channels=
("fast",))`, Direction 5 single layer; B budget). Direction 5b reference multi-channel was not run (mtrf runs only on
the injected-fault harness). Modes: `default` (label-free default for B) and `equal_<ref>`: each baseline's single knob
(threshold; h multiplier; loop budget for raw_basic / v1_od7w / fm_fast) bisected on the monitored days, without
labels, to the largest realised load <= the load of the reference fleet_monitor on the same run.

## Metrics

Load = total tickets per 100 unit-months (valid unit-days of monitored units / 30.4375), all channels counted; false
tickets (open outside [onset, end + 2 d]) per 100 unit-months raw and, on Hill of Towie, with unit-days of commanded /
grid / environment / unavailable stops (`load_hill_of_towie` events, +- 2 d) exempted; recall (strict) and covered
recall; EWR (lag 2) where lost energy is defined; TTD median / P90; recall by duration bin {1, 2-6, >= 7 d}; worst
calendar month vs the Poisson envelope M + z_(1-1/m) sqrt(M) at the realised rate, full months only; B in {2, 5, 10}
(LEAD: 5). Real data: one realisation (seed 0); the only randomness is the bootstrap (seed 0, 2000 resamples).

## Tests as written (JOURNAL_DECISION.md)

**J3.** Primary budget B = 5. On each of hot_ho, 2107, care_c2: let L = load of fm_frozen; each baseline is matched to
L (mode equal_frozen); the best label-free baseline is the one with the highest recall among the eight (chosen on the
same labels, which favours the baseline). fm_frozen "passes" the fleet if recall(fm) >= recall(best). It is
"significantly worse" if the 95 % percentile CI of recall(fm) - recall(best), paired bootstrap resampling whole units
(blocks), has upper bound < 0. J3 passes if fm passes on >= 2 of the 3 fleets and is significantly worse on none.
B = 2 and 10, the CIs against every baseline, and the equal_library / equal_deep references are reported, not decisive.

**J1 (Hill of Towie 2016-2019).** At B in {5, 10}: fm_frozen annual realised total load <= 1.2 B for every monitored
calendar year (2017, 2018, 2019) and overall; worst full calendar month <= the Poisson envelope. Pass needs both
budgets.

Anything run after the held-out numbers are seen is post hoc and labelled so; no held-out run is repeated with another
config as primary.

## Amendment 2026-10-21 (before any held-out result was kept)

The coordinator fixed a bug in `deep_priority` (commit 82f0a7c: a deep opening is never fed back; `deep_priority=False` is
byte-for-byte unchanged). The deep-on design-grid numbers of the first design run
(`results/jreal_design/20261021T134318Z-5f9d5ef`) were computed with the bug. The primary frozen config (deep off) and its
selection are unaffected and are kept. The secondary row `fm_deep` of the held-out runs uses the fixed code (branch
merged before the held-out runs that are reported). The design grid is re-run with the fixed code; if its rule would
select another config, the primary stays as registered and the fixed deep-on config is reported as a labelled
secondary. Two earlier held-out launches (hot_ho, care_c1, care_c2; 2107 killed) used the pre-fix deep code and a
scoring bug for unmonitored units (CARE only); they were discarded unreported-in-tables and rerun; primary and baseline
numbers do not depend on either change.
