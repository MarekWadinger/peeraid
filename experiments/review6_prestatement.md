# Pre-statement: analyses for the sixth fresh review (2026-10-30)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Methods, ports, credit rule (a new opening), bootstrap and t intervals are as in `research/results/decoupling.md`,
`review3_analyses.md` and `review4_analyses.md`.

## C1 (wind): masking at the separate monitor's own count

- **Fleets.** Hill of Towie, Penmanshiel, Kelmarsh (development years), recorded fault stops, 24 h floor.
- **Comparison.** Our separate alarms (outage + lasting loss, final method) at the stated cuts (k = 1), against our
  combined single alarm with both cuts scaled by one factor so that its **total** false openings (both alarm types)
  match the separate monitor's own total at k = 1. This is the wind analogue of E1-P.
- **Measures.**
  - Recall of fault stops: separate minus combined, paired bootstrap.
  - The share of stops that begin under an already open alarm, for each design.
- **Reading.** "Masking costs recall on real wind stops at equal false alarms" if separate minus combined is above 0
  with the 95 % interval excluding 0, pooled.

## C2 (PV): one-day against three-day trigger at PV reference budgets

- **Setup.** The fault-free PVDAQ 9069 strings with the manuscript's injected outages (one or two days) and lasting
  steps (5–30 %), 20 seeds.
- **Sweep.** Our outage alarm with a one-day trigger and the same alarm with a three-day trigger, over a grid of
  outage cuts. For each, false openings per string-year and recall of outages and of steps (new opening).
- **Reading.** Read both curves at 0.056 and 0.005 false alarms per string-year (the upper and lower string
  references), interpolating where needed: report the one-day minus three-day recall. Descriptive.
  - Report "not reachable" where the curve cannot reach a budget.
  - Note that the injected outages last one or two days, so this curve contrasts the triggers on those outages; steps
    are reported as well.

## C3 (withheld Hill of Towie 2025): re-match inside the bootstrap

- **Setup.** P2 (ours against the duration rule) with our cut re-matched to the duration rule's false-alarm count
  inside each of 2000 paired bootstrap draws (turbines × months).
- **Measure.** The difference interval, against the stored +0.52 [0.14, 0.86], which keeps the match fixed. Also
  without the nine-turbine cluster. Post hoc and descriptive; no P1–P4 verdict changes.

## How results enter the paper

All three are reported whatever their direction.

- **C1.** It decides whether the paper may say that masking costs recall on real wind data at equal false alarms. If
  not, the paper states that on wind the cost was not shown at equal false alarms.
- **C2.** It decides whether the closing recommendation extends to PV string budgets or stays limited to wind
  budgets.
- **C3.** It replaces or supplements the P2 interval.
