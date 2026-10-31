# Pre-statement: low budgets in openings (twelfth review, 2026-11-01)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Everything is as in H3 of `experiments/review11_prestatement.md` (harness `experiments/review11.py`), except the count
that is matched.

## H4 (wind): per-farm one-day against three-day at budgets of total openings

- **Why.** H3 matched exempt false alarms, which need labels and a status log. An energy-only party sees only its
  openings, true or false.
- **Budgets.** 1.0 and 2.0 total openings (true or false, exempt or not) per turbine-year, per farm. Each trigger's cut
  is set per farm by the same bisection so that its total openings reach round(budget × turbine-years), accepted within
  0.8–1.25 times the target; widen the bracket only as in F3 and report it.
- **Measures.** Per farm and pooled: recall of 1 d and 3 d, 1 d − 3 d with the paired bootstrap (cuts fixed at their
  full-sample match), the cuts, and each alarm's exempt false alarms per turbine-year at that cut (to translate the
  budget into the paper's other unit).
- **Reading** (descriptive). Report every farm's difference and interval; state where an interval excludes 0 in either
  direction.

## How results enter the paper

Reported whatever the direction. The abstract, Discussion and Conclusion state the budget bound in openings per
turbine-year where these results support one, with the per-farm resolution; the supplement section S22 gets the table.
