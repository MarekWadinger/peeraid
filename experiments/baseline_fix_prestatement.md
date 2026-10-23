# Baseline fix: pre-statement (written and committed BEFORE any comparison run)

Finding being tested: `research/results/hot_false_outages.md` (32 % of Hill of Towie false outage openings come from a high protected baseline; T13 alone 368).

Step 1 result (reproduction, `tests/test_alarm_types.py::test_frozen_baseline_latches_...`): **no sign, exclusion, warm-up or NaN bug**. The rule is
implemented as written. The cause is a latch by design: once the baseline b is above the unit's true level (a past excursion, or noisy low-wind days
that were learned only when high), x = d - b stays below -d_small, the alarm never closes, the baseline is frozen, and it never comes back down.
So variant B (bug-fixed frozen baseline) does not exist and is not run.

Variants (everything else unchanged: window 90, d_big 0.5, d_small 0.05, n 7, groups "string", thresholds, folds, seeds, competitors):
- A: current baseline (frozen while the simple rule's alarm is open). `baseline = "frozen"`.
- C: trailing median of the last 90 valid days, all days, no freeze. `baseline = "rolling"`.

Runs: `types_wind` (Hill of Towie, Penmanshiel, Kelmarsh; seed 0, deterministic) and `types_pv` (PVDAQ 9069, 7333; seeds 0-19) once per variant.
No tuning, one run per variant.

Reported: wind false outage alarms per turbine-year (exempt convention), outage recall at published setting, outage recall at each competitor's false-alarm
count (rule_xy, Leloux, 2021 method) with the unit x month paired bootstrap of `types_summarise`; PV injected outage recall, persistent (step) recall, and ramp recall.
Ramps are scored by the monthly slow-loss report, which does not use the baseline, so they cannot change between A and C in `types_pv`. To expose what
the freeze protects I also report the persistent type on the injected ramps (extra scoring, same injections, ours; added for this test only).

Decision rule (stated now): keep C if on Hill of Towie false outage alarms per turbine-year fall by at least 25 % AND pooled wind outage recall (published setting)
does not fall by more than 0.03 AND PV outage recall does not fall by more than 0.03. Otherwise keep A. PV persistent and ramp cost is reported plainly, not part of the rule,
because the freeze exists for it; if C loses more than 0.10 there, say so and flag it as the price.
Every fleet has been seen before; this is exploratory, not confirmatory.
