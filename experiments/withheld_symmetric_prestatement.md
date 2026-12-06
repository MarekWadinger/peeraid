# Withheld year, symmetric design: pre-statement (POST HOC)

Written before the first run. **Post hoc**: Hill of Towie 2025 was already scored once under the pre-registered protocol
([`withheld_hot2025_preregistration.md`](withheld_hot2025_preregistration.md), run `results/withheld_hot2025/20261025T203807Z-4b3ac9a`).
The author approved this second scoring of the same year to show the paper's symmetric comparison there. It carries no
pre-registered gate and every output says so.

## Question

Does the symmetric design of the headline (every method tuned alike to common budgets) give the same order of methods on the
withheld year as on the three development farms?

## Settings (nothing new)

- Code path: [`review26_r1.py`](review26_r1.py) unchanged (methods `ours_1d`, `ours_3d`, `rule_xy`, `leloux_pub`, same brackets,
  targets `round(B x turbine-years)`, `tc.match_count`, accept 0.8 to 1.25 of the target) plus the prediction rule
  (`papatheou_port`, bracket [0.3, 8.0], `competitors.papatheou_evs(alpha=10**-x, groups="fleet")`) exactly as in
  [`review28.py`](review28.py), the run that gave the prediction rule's symmetric rows (0.44 at 2 alarms). Only the fleet changes:
  the fold of [`withheld_hot2025.py`](withheld_hot2025.py) (`build_fold`: history 2024, scored 2025, labels
  `hill_of_towie_fault_labels` unchanged, exemption and credit rule as there).
- Budgets as in the development run: false 0.5, 1.0, 2.2, 3.3 (exempt false alarms per turbine-year) and open 1.0, 2.0, 4.0
  (all alarms per turbine-year). Headline: `open2.0`.
- Statistics: paired unit x calendar-month bootstrap, 2000 draws, 95 % percentile ([`review_summarise.py`](review_summarise.py)).
  One farm-year, so "pooled" equals that farm.

## Expected reading and verdict rule

Reading, stated in advance: ours_1d at least level with every method at every mode, as on the development farms. With about 29
stops the intervals are wide, so most differences will include zero. Verdict: a difference counts as resolved only if its
interval excludes zero; no gate. A cell that cannot be matched within 0.8 to 1.25 of its target is reported as not matchable.
Any deviation forced by the data is stated in the result note, not fixed silently.
