# Analysis plan: round 4 analyses L1 to L9

Taken word for word from the pre-statement of the working note for these analyses, committed on 2026-10-28 at 11:33
(+01:00), before their first run (`20261028T103519Z`, UTC). The analyses are post hoc and exploratory: every fleet and year had
been seen before. Links to working notes that are not in this repository are plain text.

Common definitions (unchanged from `review_analyses.md`): a fault is detected only by a NEW opening in [onset, end + 2 days]; "exempt false
openings" are openings outside a labelled fault window that do not touch an exempt stop; "raw false" ignore the exemption; "total openings" ignore
labels and exemption. Matching = log bisection of d_big over [0.06, 1.5], 24 steps, accept 0.8 to 1.25 times the target, ties to the more sensitive cut;
a match outside the accept range is flagged and left out of pooled rows. Code reuses [`experiments/review_core.py`](review_core.py); new experiments are `round4_*`.

**L1. Withheld year, one-day against three-day trigger (post hoc, does not alter P1-P4).**
Question: on Hill of Towie 2025 (29 faults, 20.07 turbine-years), with both variants matched to rule_xy's exempt false-alarm count (stored: 69), how much
recall does the 3-day trigger lose against the 1-day trigger? Outputs: recall difference (1-day minus 3-day) with interval; the same without the 9 faults
starting 2025-10-03; by stop-length bin (2 days, 3-6 days, >= 7 days; the year has no stop longer than 6 days).
Expected reading: the 3-day variant loses recall, point difference about 0.3 (development farms: 0.314); with 29 faults the interval may reach 0.
Not-matched cuts are reported as such.

**L2. Cause of the final method's exempt false outage openings (577 / 81 / 42 expected).**
Question: after the rolling-baseline fix, do the remaining false openings at Hill of Towie come mostly from low-wind days? Categories are those of
`hot_false_outages.md` (a fault stop shorter than one day, i.e. a real SCADA/status fault stop below the label rule; b other stop
not exempt; c derating; d partial data; e low wind / low energy day, cut 10 % of one turbine's rated day, sensitivity 5 % and 15 %; f icing / local wind
deficit; g unexplained; h high baseline = largest part is the baseline; i long stop unlabelled), classified by the same code with the rolling baseline.
Added: share of false openings that re-open within 7 days of the same turbine's previous close. Counts and shares per farm.
Expected reading: low wind (e) is the largest class at Hill of Towie (>= 40 %), the baseline class (h) is small (< 10 %, it was 32 % with the frozen
baseline), sub-day fault stops (a) are 5-15 %, and at least 30 % are re-openings within 7 days at Hill of Towie.

**L3. Label-free matching robustness.**
Question: do the one-day advantage over the duration rule (rule_xy) and the near-tie with the per-test peer rule (`leloux_pub`, also `peers_leloux`
and v2021 reported) survive when our cut is matched on (a) total openings (no labels, no exemption) or (b) raw false openings (labels, no exemption)
instead of exempt false openings? Pooled recall difference over the three farms with interval (a match outside 0.8-1.25 flagged and left out of the pool).
Also ours 1-day against ours 3-day at the duration rule's total-opening count.
Expected reading: advantage over rule_xy survives under both matches (interval above 0), near-tie with `leloux_pub` survives (interval contains 0),
against v2021 the advantage survives; the 1-day minus 3-day gap stays about 0.3.

**L4. Why the one-day alarm at the duration rule's exempt count misses faults (about 53 of 293).**
Each missed fault is placed in the first applicable class, in this order: (i) alarm already open on the day before the onset; (ii) every day of
[onset, end + 2 days] is invalid (no x: low-energy gate or invalid peer median) or the alarm is not enabled; (iii) x never below the cut on a valid day
of the window; (iv) other. Counts per farm.
Expected reading: (i) is the largest class (>= 30 % of the misses, from analysis C: 19 of 293 faults start under an open alarm, so at most 19 of
about 53, i.e. <= 36 %), (iii) is the other large class, (ii) small.

**L5. ESWA 2024 reference row (safeband, safeband_deficit) on PV under the strict credit rule.**
The stored per-fault records of `eswa2024_reference_pv` hold only the existing rule (alarm already open counts), so the PV scoring is re-run
(same injections, seeds 0-19, fleets 9069 and 7333, same alarms) recording both rules. Report recall of step, ramp, outage under both rules (mean and
sd over the 40 fleet x seed pairs), next to ours (published option A, from the stored `review_pv_*` runs; strict: outage 0.919, step 0.819, ramp via
the persistent type 0.752).
Expected reading: the reference row loses recall under the strict rule on steps and ramps (>= 0.05) because its daily flags keep the alarm open and
broken up; outage recall unchanged (0.75).

**L6. PV false-alarm rates per fleet and type, published option A, stored runs.**
From `types_pv_opta` clean fleets (openings of the fault-free fleet, per unit-year, per type: outage, persistent) for PVDAQ 9069 (strings) and 7333
(inverters), plus the slow-loss report lines; and the SolarEdge case modules from `journal_case_final`. Compared by the author with the unit-level
references (strings 0.005-0.09, inverters 0.55-1.55 tickets per unit-year); I report only the rates.
Expected reading: 9069 outage + persistent about 0.65 per unit-year (above the string reference), 7333 persistent about 0.8 (inside the inverter reference).

**L7. Folding counts and sensitivity of the final method on the three dev farms.**
Confirm folded outage openings 93 / 12 / 15 (inside a labelled fault 4 / 3 / 3). Sensitivity row with folding applied (the events of
`fleet_wide_events`, share 0.3, built from openings of both types; for the outage type every folded outage opening is dropped except the first of
each event, ties by unit order): recall and exempt false openings per turbine-year (strict: dropped openings cannot credit a fault; lenient:
recall unfolded, false count = unfolded minus folded false-exempt plus one per event that contains a false-exempt folded outage opening).
Expected reading: the counts are confirmed; folding lowers pooled exempt false openings by less than 10 % and the strict recall by less than 0.02.

**L8. When in the stop the one-day alarm opens (practitioner addendum).**
For the 1-day outage alarm at the published cut (0.5) and at the duration rule's exempt count: among faults credited, the share whose first opening in
the window falls on or before the labelled stop end (against the tail end + 1 .. end + 2 days), and the median remaining stop days after the first
alarm (end - opening day, for the openings on or before end). Pooled and per farm.
Expected reading: at least 90 % of credited openings fall inside the labelled stop; median remaining stop days about 1-2.

**L9. Workload of every output type (practitioner addendum).**
Final method, three dev farms and the withheld year: data-problem alarm openings in the monitored period (per turbine-year, per farm-week),
slow-loss report lines per turbine-year (wind), fleet-wide events per farm-year (share 0.3, openings of both types). Context rows (from L7 / E): outage and
persistent openings per turbine-year. Not-run/NA is stated where a fleet has no data.
Expected reading: data alarms are rare (< 0.5 per turbine-year), slow-loss lines below 1 per turbine-year, fleet-wide events a few per farm-year.
