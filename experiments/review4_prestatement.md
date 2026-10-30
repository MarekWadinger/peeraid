# Pre-statement: analyses for the fourth fresh review (2026-10-30)

Written and committed **before** any of the runs below. Readings follow the rules here; nothing is re-tuned after
seeing results. Methods, ports, matching, the strict credit rule and the intervals are as in
`research/results/decoupling.md` (E1) and `research/results/review3_analyses.md` (A2), unless stated otherwise.

## B1 (PV): standing-alarm cost with steps that get repaired

- **Setup.** As E1 (PVDAQ 9069 and 7333, 20 seeds, masked case: a 5–30 % step, then a one- or two-day outage on the
  same unit Δ days later, Δ uniform in 10–60 days). One change: the step now **ends** after a finite length L, after
  which the unit returns to normal. The outage still falls inside the step: Δ is drawn in [10, L − 3] days.
  - Step lengths: L ∈ {20, 40, 60, 90} days, plus the E1 reference (to the end of the year).
  - L = 20 uses Δ in [10, 17].
- **Methods**, each at its published setting:
  - ours decoupled (outage + lasting-loss alarms);
  - ours combined (first, single-alarm rule);
  - combined + reflash;
  - the published per-test peer rule (Leloux, 1 d, library `peers_leloux` n = 1);
  - the duration rule;
  - Ali's peer index.
- **Measure.** Masked-outage recall: a new opening within 3 days of the outage onset. Also report each method's
  outage-only control recall from the same run, so the drop from control to masked case is visible per method.
- **Reading.** The standing cost is "shown at finite step length" if, at L = 40, the combined rule's masked-outage
  recall is below its own outage-only control recall by more than 0.2, with the 95 % interval of that drop excluding
  0. The same drop is reported for the published per-test peer rule and the duration rule.

## B2 (wind): energy recoverable under a response lag

- **Setup.** As A2 (24 h label floor, pooled over the three farms, at the duration rule's false-alarm count). The
  energy counted is the stop's lost energy from the notification day plus a response lag R to the stop's end, for
  R ∈ {0, 1, 3, 10} days.
- **Comparisons:**
  - ours (1 d) against the duration rule;
  - ours (1 d) against our 3-day variant.
- **Reading.** Descriptive. Report the lag R at which each difference's 95 % interval first includes 0.

## How results enter the paper

Both are reported whatever their direction.

- **B1.** If its reading holds, the standing-alarm claim names the finite-length result and the published per-test
  rule's drop. Otherwise the paper presents masking as a mechanism shown on constructed cases only.
- **B2.** It sets the response time up to which the abstract's notice claim holds.
