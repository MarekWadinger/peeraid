# Pre-statement: low-energy gate and a two-day trigger (thirteenth review, 2026-11-01)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Harness, folds, labels, strict credit, deficit days, matching (bisection to 0.8–1.25 times the target) and the paired
bootstrap (cuts fixed at their full-sample match) are as in A1 (`experiments/review3_wind.py`) and H3/H4
(`experiments/review11.py`, `review12.py`). Development years, published labels, 293 stops.

## H5 (wind): does the low-energy gate inflate the trigger gap?

- **Why.** The gate makes a day invalid for every unit when the fleet-median energy is in the bottom 10 % of its
  trailing 30 days. Inside a full stop such a day would be a deficit day (d = −1); removing it can shorten a stop below
  three deficit days, which costs only the three-day trigger.
- **Variants** of our outage alarm's validity (one-day and three-day arms alike; the history, baselines and every other
  setting unchanged, the baselines recomputed under the variant):
  - **reference:** gate on (published);
  - **(a) gate off:** every day with a positive peer median is valid;
  - **(b) stopped units stay valid:** gate on, except that a unit-day with energy at most 10 % of the peer median
    (d ≤ −0.9) and a positive peer median stays valid on gated days.
- **Target.** The duration rule as published (gate on), its exempt false-alarm count per farm, as in A1. Both of our
  arms are re-matched to it under each variant.
- **Measures**, pooled and per farm: recall of 1 d and 3 d, 1 d − 3 d with the paired bootstrap, 1 d − duration rule;
  P_b, the share of stops with 0–1, 2 and ≥ 3 deficit days, counted under the variant's validity with the variant's
  matched three-day cut; the matched cuts.
- **Reading.** "The trigger result is robust to the gate" if the pooled 1 d − 3 d is above 0 with the 95 % interval
  excluding 0 under both variants. Report the range of the pooled gap and how P_b moves.

## H6 (wind): a two-day trigger

- Our outage alarm with k = 2 (Eq. (trigger) of the manuscript), cut matched per farm like the other arms:
  - at the duration rule's exempt false-alarm count (A1 target), gate on;
  - at 2.0 total openings per turbine-year (H4 target).
- **Measures**, pooled and per farm: recall of 1 d, 2 d and 3 d; 1 d − 2 d and 2 d − 3 d with the paired bootstrap;
  at the duration rule's count also by deficit-day bin (bins as in A1, counted with the three-day variant's cut).
- **Reading** (descriptive). Report every difference; state whether 1 d − 2 d excludes 0.

## How results enter the paper

Reported whatever the direction.

- **H5.** One sentence in Section 6.3 and a table in the supplement. If the gap is not robust to the gate, the abstract,
  highlights and the first contribution give the gate-conditional size.
- **H6.** One sentence in Section 6.3 and the supplement table. If 1 d − 2 d does not exclude 0, the abstract,
  Discussion and Conclusion say "need not wait three days" and that one and two days were not separated.

## Addendum, before any run: H7 (wind) — deficit days without labels, and the three-day misses

- **Label-free deficit days.** Count a stop's deficit days as its valid days with d ≤ −0.9 (unit energy at most 10 %
  of the peer median: a fully stopped day), a fixed cut that needs no labels. Report P_b (bins 0, 1, 2, ≥ 3) and the
  1 d and 3 d bin recalls at the duration rule's count (A1 cuts), pooled and per farm, and the Eq. (stopmodel)
  prediction of each farm's gap from its own label-free P_b with the other two farms' bin recalls (as in M1/D2).
  Descriptive; the paper offers Eq. (stopmodel) as an operator tool only if the predictions are within 0.05 of the
  measured gaps on all three farms, and otherwise only as a decomposition.
- **Bins 0 and 1 apart** under the published (label-matched) count as well.
- **Three-day misses by cause.** Of the three-day variant's misses at the duration rule's count: how many began while
  its own alarm on that turbine was already open (no new opening possible), as S16 reports for the one-day alarm.
