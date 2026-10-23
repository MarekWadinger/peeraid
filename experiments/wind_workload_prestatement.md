# Wind workload fit: pre-statement (written before any run)

Claim: the persistent alarm can be set to fit a wind operator's workload, label-free, at the central grounded rung of 3.3 tickets per turbine-year
(rungs 0.5 / 3.3 / ~8, `research/literature/10b_workload_wind_standards.md`).

Rule (ours, not an industry figure):
- Per wind fleet (Hill of Towie, Penmanshiel, Kelmarsh), using the fleet's first (history) year only, set D_small as the smallest value on the grid
  0.05, 0.06, ..., 0.49 (the library needs D_small < D_big = 0.5, so 0.49 is the top of the grid; noted before any run) such that total alarms (outage + persistent openings) on the history year are <= 3.3 per turbine-year.
  If no grid value reaches it, take 0.49 and say so.
- Outage stays as it is (D_big = 0.5).
- Freeze D_small and D_big, run forward on the remaining years with the v6 folds. No labels set anything.
- Report per fleet and pooled: total alarms per turbine-year against 0.5 / 3.3 / 8; outage recall and persistent-type recall on the real fault
  labels, precision, delay; recall of the combined alarm at each competitor's false-alarm count (rule_xy, Leloux, 2021 method) with the unit x month
  bootstrap as in `research/results/alarm_types.md`.
- Second option, stated explicitly: persistent alarm off on wind (outage only), total alarms per turbine-year from the existing run.
- Every fleet has been seen before; this is exploratory, not held out.
