# Review 26 pre-statement: symmetric matching (R1) and the long-stop fix (R2)

Written and committed before the first run. Both analyses are **post hoc and exploratory**: the three development wind farms
(Hill of Towie 2016-2024, Penmanshiel, Kelmarsh; 293 stops, 24 h floor) were seen many times. The withheld Hill of Towie 2025
year is not loaded. The library is unchanged; the variants live in `experiments/review26_*.py` as labelled ablations.
Harness, exemption (logged non-fault stops set aside, 2 grace days), credit (a new opening in [onset, end + 2 days]), paired
unit x calendar-month bootstrap (2000 draws, 95 % percentile) and matching (log bisection, 24 steps, accept 0.8 to 1.25 of the
target, ties to the more sensitive setting, `tc.match_count`) are those of `review_wind` / `review3_wind` (A1).

Question source: an external reviewer.

## R1. Symmetric matching

Reviewer's point: only our threshold is tuned per farm with labels, the competitors keep published thresholds.

Settings. Per farm, a budget sets a target count; every method then moves ONLY its own single scale parameter to reach it:

- Labelled budgets B = 0.5, 1.0, 2.2, 3.3 exempt false alarms per turbine-year: target = round(B x turbine-years) of the farm,
  counted as exempt false openings (as everywhere).
- Label-free budgets B_open = 1, 2, 4 total openings per turbine-year: target = round(B_open x turbine-years), counted as all
  openings in the monitored window (`n_open` of `bench_core.score`, as `review11`).

Methods and their one parameter:

- ours 1 d: outage cut, bracket [0.06, 1.5] (rolling baseline, one valid day; `review_core.Sim.episodes`).
- ours 3 d: the same cut with a three-day on-delay.
- duration rule (`peer.rule_xy`, port of Severiano 2026): the single factor x of `rule_xy(threshold=x)`; the minor rule is
  deficit > x for 7 days, the major rule deficit > 2x for 3 days. Published x = 0.2 (ratios 0.80 / 0.60), i.e. the deficits
  0.2 / 0.4. Scaling both deficits by one factor is exactly `threshold`. Bracket [0.03, 1.0] (at x >= 0.5 the major rule can never
  fire; at x >= 1.0 neither can).
- Leloux 1 d: the published per-test rule, alarm when the score is below median - k sigma on one day (`jam_core.native` leloux
  with cut k, n = 1; published k = 3, our 1-day reading is the published one), bracket k in [0.3, 8.0].

A cell whose realised count is not within 0.8 to 1.25 of the target is "not reachable"; it is reported and left out of pooled
comparisons (the farm drops from the pooled rows of every pair that involves the method).

Reported: pooled recall of each method at each budget (293 stops, or the farms reached), realised counts, and paired pooled
differences with intervals: ours 1 d - duration rule, ours 1 d - Leloux 1 d, ours 3 d - duration rule, ours 1 d - ours 3 d.

**Reading (fixed now).** "The lead over the duration rule survives symmetric tuning" if ours 1 d - duration rule > 0 with the
95 % interval excluding 0 at B = 2.2 exempt AND at B_open = 2. Everything else is reported whatever the direction; no
multiplicity correction (descriptive, post hoc).

## R2. Long-stop fix

Reviewer's point: the rolling outage baseline learns outage days, so a stop longer than about six weeks pulls the baseline down
until its own alarm closes, and the unit cannot open a new alarm for about 45 valid days afterwards (the earlier note G saw
alarms closing after 43-46 days on all three alarmed long stops).

Variant (a **method change after the withheld test, evaluated on development data only**; the frozen option A is not changed):
the outage alarm's rolling 90-day baseline skips the valid days on which the unit's outage alarm is open (the baseline is frozen
while open and learns again once the alarm closes), everything else unchanged. Built from the library `simple_rule._simulate`
with `freeze=True` and the persistent rule switched off (d_small very large), so that only the outage state freezes the buffer.
Check: the same call with `freeze=False` must reproduce `Sim.episodes` (and so the library's rolling outage episodes).

Measures, stated (rolling) against the variant, (i) at the stated cut 0.5 and (ii) re-matched to the duration rule's published
exempt false count (as A1) for both:

1. Exempt and raw false alarms per turbine-year, per farm and pooled; pooled recall (with a paired interval).
2. The 4 labelled stops of >= 30 days: alarmed (credited), alarm open days / stop days, whether the alarm closed while the
   turbine was still down (an alarm opened inside the stop that closes before the stop ends).
3. Recall of stops that start 1 to 45 calendar days after the end of a stop of >= 30 days of the same turbine (n reported; likely
   very small; calendar days stand in for the 45 valid days).
4. The risk the fix creates: the longest outage alarm opening outside labelled faults (raw false, and exempt false), the number
   of such alarms lasting > 30 days, and the number of alarms still open at the end of the data.

**Reading (fixed now).** "The fix removes the long-stop failure without cost" if (a) no long stop's alarm closes while the
turbine is down under the variant, (b) pooled recall at the duration rule's count changes by less than 0.02 (point estimate,
variant - stated), and (c) the exempt false alarms per turbine-year at the stated cut 0.5 rise by no more than 10 % (pooled).
Otherwise "not without cost" (or "not removed"). Everything is reported either way.

## Side item (stored runs, no new run)

L8 (`results/review/L8_open_vs_stop_end.csv`): the share of our outage detections whose alarm opens on or before the labelled
stop end and the median days remaining, read as stored.
