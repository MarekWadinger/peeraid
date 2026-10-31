# Pre-statement: Hill of Towie label-rule sensitivity (tenth fresh review, 2026-10-31)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Methods, competitor ports, matching (bisection of our cut to 0.8–1.25 times the duration rule's false-alarm count,
re-matched for every label variant), the strict credit rule (a new opening), deficit days and the paired bootstrap
(turbines × months within farm, 2000 draws, cut fixed at its full-sample match) are as in
`research/results/review3_analyses.md` (A1, template `experiments/review3_wind.py`) and `review7_analyses.md` (M1/D2).

## G1 (wind): does the trigger result depend on the Hill of Towie label rule?

- **Why.** The Hill of Towie label rule was chosen after seeing the data and supplies 184 of the 293 stops. A short
  merge gap can split one long stop into several short ones, which would raise the share of short stops and the
  one-day against three-day gap.
- **Published rule (reference).** A downtime run is a run of 10-min periods with the turbine ready < 50 % of the
  period, merged across gaps of at most 1 h, longer than 24 h; it is a fault stop when the fault stop-cause timer has
  the most seconds over the run (plurality); commanded, grid, environment and unavailable runs are exempt.
- **Variants** (3 × 2 = 6, the reference included), applied to fault and exempt runs alike:
  - merge gap: 1 h (reference), 6 h, 24 h;
  - dominance: plurality (reference), or majority: the fault timer holds at least 50 % of the run's summed
    stop-cause seconds. A run with a fault plurality but no majority becomes exempt (neither true nor false), as
    shorter fault stops did under the label floors of A1.
  - The 24 h floor, the 50 % ready threshold and the Penmanshiel and Kelmarsh labels are unchanged.
- **Measures**, at the duration rule's false-alarm count, for Hill of Towie alone and pooled over the three farms:
  - number of fault stops; share with at most two deficit days (counted with the variant's matched three-day cut);
  - recall of our outage alarm (1 d), of the same alarm with a three-day trigger (3 d) and of the duration rule;
  - 1 d − 3 d and 1 d − duration rule, with 95 % paired bootstrap intervals.
- **Reading.** The trigger result "is robust to the Hill of Towie label rule" if the pooled 1 d − 3 d difference is
  above 0 with the 95 % interval excluding 0 under every variant. Also reported: the range of the pooled point
  estimates across variants and how the share of short stops moves with the merge gap.

## How results enter the paper

Reported whatever the direction, as one sentence in the Results or Limitations and a table in the supplement.

- **If robust:** the paper states that the trigger result holds under every variant, with the range of the gap.
- **Otherwise:** the paper states under which variants it fails, and the abstract and Conclusion say that the size of
  the result depends on how stops are merged.
