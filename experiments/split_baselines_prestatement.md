# Split baselines (variant D): pre-statement (written and committed BEFORE any run)

Question: can each alarm type have its own baseline, so that the outage type gets the wind false-alarm cut of the rolling baseline (C) and the persistent type keeps the lasting-fault coverage of the frozen baseline (A)?

Evidence behind the idea: `research/results/baseline_fix.md` (rolling cuts wind false outages 35-59 %) and `research/results/alarm_duration.md` (rolling drops lasting-step coverage from 0.84 to 0.16).

Variants (everything else unchanged: window 90, d_big 0.5, d_small 0.05, n 7, groups "string", folds, seeds, injections, competitors):
- A: both types frozen (current default).
- D: outage type `outage_baseline="rolling"`, persistent type `persistent_baseline="frozen"`. No tuning, one run per variant.

Runs: `types_wind` (Hill of Towie, Penmanshiel, Kelmarsh, seed 0, with the matched comparison against rule_xy, Leloux and the 2021 method), `types_pv` (PVDAQ 9069 and 7333, seeds 0-19) and `alarm_duration` (same seeds and injections as `types_pv`). A is the stored run of each (same commit family, same numbers expected: 8.61 Hill of Towie false outage alarms per turbine-year, step coverage 0.840); A is re-run if no clean stored run reproduces them.

Keep-D rule (all three must hold):
1. Hill of Towie false outage alarms per turbine-year (exempt convention) are at least 25 % below A's 8.61, i.e. at most 6.46.
2. Pooled wind outage recall (published setting, three fleets) is no more than 0.03 below A's.
3. PV lasting-step coverage (pooled, as in `alarm_duration`) is no more than 0.10 below A's 0.840, i.e. at least 0.740.

Otherwise keep A. Also reported, not part of the rule: false alarms per fleet, matched recall at each competitor's count, PV outage / step / ramp recall.

Expectation (stated now): D equals C on the outage type and A on the persistent type by construction, so rule 1 and 2 should pass as for C (-59 %, +0.004) and rule 3 should pass unless the two types interact through shared state. They do not share state in the code (each type reads its own simulation), so a failure would be a surprise.

Every fleet has been seen before; this is exploratory, not confirmatory.
