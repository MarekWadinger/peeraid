# Pre-statement: analyses for the seventh fresh review (2026-10-30)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Methods, ports, the strict credit rule (a new opening), the exemption, the bootstrap (turbines × months, 2000 draws)
and the t intervals are as in `research/results/decoupling.md`, `review4_analyses.md` and `review6_analyses.md`.

## D1: masking cost across realistic budgets, cuts set separately

- **Designs:**
  - separate outputs (outage alarm + lasting-loss alert, final method);
  - combined single alarm (first rule);
  - combined + reflash.
- **Cut setting at each budget B** (exempt false openings per unit-year, all openings of the design counted):
  1. Set the alert cut so that the alert alone raises B/2 false openings (bisection).
  2. With that alert cut fixed, bisect the outage cut so that the design's total reaches B.

  Each design gets its own outage cut; all share the alert-cut rule. Where a design cannot reach B, report "not
  reachable".
- **Wind** (three farms, development years, 24 h floor): B ∈ {0.5, 1, 2.2, 3.3, 8} per turbine-year. Measure the recall
  of fault stops, and the share of stops that begin under an open alarm or alert of the same unit.
- **PV** (PVDAQ 9069, E1 masked case, steps repaired after 40 days as in B1, 20 seeds): B ∈ {0.056, 0.64} per
  string-year. Measure masked-outage recall.
- **Reading.**
  - The standing cost holds at a realistic wind budget if separate minus combined is above 0, with the 95 % interval
    excluding 0, at B = 2.2 **or** B = 3.3 (pooled).
  - On PV, report the difference at 0.056.
  - In every case, report how the difference changes with B.

## D2: does the stop-length distribution predict the cost of waiting?

- **Model** (no new parameters): the recall of an n-day trigger is the sum over deficit-day bins k ∈ {0–1, 2, ≥3} of
  P(k) × r_k(n). Here P(k) is the fleet's share of stops in bin k and r_k(n) the bin recall. The predicted one-day
  minus three-day gap is the sum over k of P(k) × (r_k(1) − r_k(3)).
- **Leave-one-farm-out (development).** For each farm, take r_k from the other two farms (at the duration rule's
  matched cuts, as in Table 6) and P(k) from the farm itself, and predict its gap. Compare with the farm's measured gap
  and its interval.
- **Ex ante (withheld).**
  - Take r_k from the three development farms, and P(k) from the Hill of Towie **2024** stops (the year before the
    withheld one), counted with the development matched cut. Predict the 2025 one-day minus three-day gap.
  - Compare with the post-hoc measured 2025 gap, +0.28 [0.03, 0.57].
  - As a sensitivity, also predict with P(k) from the 2025 stops themselves.
- **Reading.** The relation "transfers" if each leave-one-farm-out prediction and the ex-ante prediction fall inside the
  measured gap's 95 % interval.

## How results enter the paper

Both are reported whatever their direction.

- **D1.** If D1 holds, the title keeps "standing alarms" as a measured cost at a realistic budget. Otherwise the paper
  states that the standing cost appears only at budgets above the reference rates, and the title or abstract is
  narrowed.
- **D2.** If D2 transfers, the waiting result is stated as a relation others can apply to their own stop-length
  distribution. Otherwise it remains a characterisation of these farms.
