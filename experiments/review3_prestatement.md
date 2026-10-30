# Pre-statement: analyses for the third fresh review (2026-10-30)

Written and committed **before** any of the runs below. Readings follow the rules stated here; nothing is re-tuned
after seeing results. Every number must trace to `results/<exp>/<run>/`. Methods, competitor ports, matching
(bisection of our cut to 0.8–1.25 times the competitor's false-alarm count), the strict credit rule (a new opening)
and the paired bootstrap (turbines and months within farm, 2000 draws) are as in
`research/results/FINAL_EXPERIMENT.md` and `research/results/decoupling.md`, unless stated otherwise.

## A1 (wind): does the cost of waiting survive a longer label floor?

- **Fleets.** Hill of Towie, Penmanshiel, Kelmarsh (development years).
- **Labels.** Fault stops with a duration floor of 48 h and of 72 h, in place of 24 h. Shorter fault stops become
  exempt: openings in them are neither true nor false.
- **Comparisons** at the duration rule's false-alarm count, under each floor:
  - (a) our outage alarm (1 d) minus the duration rule;
  - (b) our outage alarm with a 1-day trigger minus the same alarm with a 3-day trigger.
- **Reading.** The waiting cost "survives the label floor" if (b) is above 0 with the 95 % interval excluding 0 at the
  72 h floor. Also reported: the share of stops with at most two deficit days under each floor.

## A2 (wind): energy still recoverable after the notification

- For each detected stop: the energy lost from the day after the notification to the stop's end, using the same
  per-stop lost-energy estimate as E5. Undetected stops contribute zero.
- **Metric.** Recoverable share = the sum over detected stops / the sum of whole-stop lost energy over all stops.
- **Comparisons**, each at the duration rule's count:
  - ours (1 d) against the duration rule;
  - ours (1 d) against our 3-day variant.
- **Also reported:** the median remaining stop days at notification.
- Descriptive; no verdict.

## A3 (PV): the whole monitor against one false-alarm budget

- **Fleets.** PVDAQ 9069 and 7333 with the manuscript's injected faults (outage, step, ramp), 20 seeds.
- **Matching.** Ours with both alarms running. Primary: both cuts scaled by one factor k (outage 0.5 k, lasting loss
  0.05 k), matched on **total** false openings to each competitor's count (duration rule, our three-day Leloux
  reading, Ali's peer index, the 2021 method). Sensitivity: only the outage cut moved.
- **Measures.** Recall per fault type, our alarm of either type opening anew within the fault window; t intervals
  over the 40 fleet–seed runs.
- Descriptive; no verdict.

## A4 (wind and PV): standing-alarm indicators for our own alarms

- For the outage and lasting-loss alarms at published cuts on:
  - the three wind farms (lasting loss as a secondary row);
  - the fault-free PVDAQ 9069 and 7333 fleets;
  - the case-study plant.
- **Indicators.**
  - open duration: median, 90th percentile, share open longer than 7 and 30 days;
  - the number of alarms open at once per site and day: mean and peak;
  - for the outage alarm, the share of labelled faults (wind) that begin while the unit's own outage or lasting-loss
    alarm is open.
- Descriptive.

## A5 (withheld Hill of Towie 2025, post hoc, labelled as such)

- **(a)** The published per-test peer rule (Leloux, 1 d, `leloux_pub`) on 2025 at its published setting, with our
  outage alarm matched to its false-alarm count. Recall difference and interval.
- **(b)** The P2 comparison (against the duration rule) with fleet-wide folding on and **re-matched**: our cut moved
  again so the folded false-alarm count matches the duration rule's.
- **(c)** The scoring where a group event names its member units. Detection then equals the unfolded score, so report
  it as such, with the false-alarm count where each group event counts once.
- Post hoc; no verdict changes the pre-registered P1–P4.

## How results enter the paper

All five are reported in the main text or the supplement, whatever their direction. A1 decides the wording of the
waiting claim:

- **If A1 (b) survives at 72 h:** the claim stands without the label caveat in the abstract.
- **Otherwise:** the abstract states that the cost is on stops one to two days short in deficit.
