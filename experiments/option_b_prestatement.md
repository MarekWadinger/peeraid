# Option B: clipping gate and off-delay on the outage alarm. Pre-statement (written and committed BEFORE any run)

Question: do two problem-grounded fixes to the outage type remove the causes of the Hill of Towie false outage alarms, and do they match or beat option A (the split baselines of `research/results/split_baselines.md`: outage type on the rolling 90-day baseline, persistent type on the frozen one)?

## The two fixes (both off by default; library arguments of `unit_alarm_episodes`)

1. **Clipping gate** (`clip_quantile=q`), problem M5 in `research/ARCHITECTURE_TRACE.md`. Source: `Hara2021ClippingStringDisconnection` (`research/literature/08c`, section 4: clipping distorts ratios of inverter energies, also in winter, and must be excluded before the comparison); mechanism on wind in `research/results/hot_false_outages.md` (the ratio to peers is capped near 1 when peers are at rated power, so a turbine sits at d near 0 and x = -b).
   Definition (label-free, from each fleet's own history, ours): for each peer group, the peer-median daily energy is the group median of the daily feature (the median `peer_residuals` divides by). A day is "near rated" for a group when that median is at least q times the largest value the group's peer median took in the history (`X_history` only, never the monitored days). On a near-rated day the outage rule is not evaluated for the group's units: no opening, no closing, the state holds (as on NaN days). The baseline and the persistent type are unchanged. The history maximum is the stated proxy for "rated output"; it is not the nameplate, and a fleet whose history never reached rated output gates its best days only.
2. **Off-delay** (`off_delay=m`), problem M8. Source: ISA-18.2 / EEMUA 191 chattering target of zero (`research/literature/10b_workload_wind_standards.md`); off-delay timers as in `xu2012performance`, `adnan2011expected`. An outage alarm closes only on the m-th consecutive evaluated clear day (x >= -d_big); a day below the cut resets the count. m = 1 is today's rule. Gated and NaN days are not evaluated, so they neither count as clear nor reset the count.

Option B = outage type on the **frozen** baseline plus both fixes; the persistent type stays on the frozen baseline in both options. Everything else (window 90, d_big 0.5, d_small 0.05, n 7, groups, folds, seeds, injections, competitors) is unchanged.

## Tuning

- Grid: q in {0.8, 0.9, 0.95}, m in {2, 3, 5, 7} (12 points). The reference points (no gate, m = 1: frozen; and option A) are reported next to them.
- Data: seen wind fleets only: Hill of Towie 2016-2024, Penmanshiel, Kelmarsh, outage type, published setting, seed 0, exempt convention, as in `split_baselines.md`. PV is not used for tuning. Hill of Towie 2025 and 2026 are never opened.
- Objective (fixed now): maximise pooled wind outage recall (detected episodes over episodes, three fleets pooled) subject to false outage alarms per turbine-year <= 3.3 on Hill of Towie, and <= 3.3 on Penmanshiel and on Kelmarsh. Ties in recall (to 3 decimals) are broken by the largest q, then the smallest m. If no grid point is feasible, B is reported as failing, and the point with the lowest Hill of Towie false rate is shown for information only; A is then frozen.
- The best point is then frozen and run once on the full comparison harness.

## Comparison (same harness as `split_baselines.md`)

`types_wind` with the matched comparison against rule_xy, Leloux and the 2021 method (wind), `types_pv` plus `alarm_duration` (PV, seeds 0-19, same injections). Table columns: option A (rolling outage baseline, frozen persistent) and option B, plus the frozen-both reference from `split_baselines.md`. Measures: wind false outage alarms per fleet, wind recall (published, pooled), matched recall, PV outage / step / ramp recall, PV lasting-step coverage, and the share of false (exempt) wind outage openings that re-open within 7 days of the same turbine's previous outage close (as in `hot_false_outages.md`; computed for each fleet, A and B).

## Freeze rule (fixed now)

Freeze B for the withheld run if all hold: (i) a feasible grid point exists; (ii) pooled wind outage recall of B >= A's minus 0.03; (iii) PV lasting-step coverage of B >= A's minus 0.10 (the persistent type is untouched, so equality is expected); (iv) PV injected outage recall of B >= A's minus 0.05. Otherwise freeze A. If B has fewer Hill of Towie false alarms per turbine-year than A and holds (i)-(iv), B is the freeze; if B is at or above A there, freeze A (simpler).

## Expectations (stated now)

The gate should cut the baseline-offset class (T13); the off-delay should cut the re-open share, and may cost PV outage recall (a 1-2-day injected outage that is followed by clear days is still found, since detection is at the opening). Fixes act on the outage type only, so step and ramp numbers must equal A's exactly. The gate on PV may remove sunny-day outage detection, which is unmeasured. Every fleet here was seen before, so the result is exploratory and tuned on the data it reports (a selection effect), not confirmatory.
