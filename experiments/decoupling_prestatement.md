# Pre-statement: does decoupling large and small faults pay off? (2026-10-30)

Written and committed **before** any of the runs below. The verdicts follow the rules stated here; nothing is
re-tuned after seeing results. Every number must trace to `results/<exp>/<run>/`.

## Why

The journal title claims that keeping an undelayed outage alarm separate from a week-long lasting-loss alarm
resolves masking in standing alarms. Three independent reviews (2026-10-30) found three gaps:

- the masking evidence is our own combined rule at unequal false alarms;
- no test puts a new outage on a unit that already has a small loss;
- masking inside the published single-stream competitor, the duration rule (Severiano 2026, minor | major), was
  never measured.

These runs test the claim where it should matter.

## Fixed for all runs

- **Methods.** Final method (option A: rolling outage baseline, protected lasting-loss baseline) as frozen for the
  withheld year. Competitors at their published settings, ported as in `research/results/FINAL_EXPERIMENT.md`.
- **Credit rule.** The strict rule: a fault counts as detected only by a **new** opening inside its credit window,
  so an alarm already open at onset gets no credit.
- **Matching.** Our cuts are moved by bisection until our false openings are 0.8–1.25 times the competitor's on the
  same fleet; the competitor stays at its published setting.
- **Intervals.** Paired bootstrap as in the manuscript: units and months within fleet, 2000 draws on wind. On PV,
  intervals over units with seeds as replicates.

## E1 (PV, the title's scenario): an outage on a unit that already has a small loss

- **Fleets.** The fault-free PV fleets used for injection in the manuscript (PVDAQ 9069 strings, 7333 inverters),
  20 seeds.
- **Injected faults.**
  1. *Masked case:* a lasting step (5–30 % loss) from day t0 that persists; then, on the **same unit**, an outage
     (≥ 1 day, energy ≤ 10 % of normal) at t0 + Δ, Δ uniform in 10–60 days.
  2. *Controls:* outage only and step only, each on separate units, with the same generators as the manuscript.
- **Methods.**
  - ours decoupled (outage + lasting-loss alarms);
  - ours combined (first, single-alarm rule);
  - duration rule (minor | major single stream);
  - Leloux per-test (1 d);
  - Ali's peer index.
- **Matching.** Primary: ours decoupled and ours combined are matched on total false openings, with **both cuts
  scaled by one factor** (outage 0.5 k, lasting loss 0.05 k). Sensitivity: only the outage cut moved.
- **Primary measure.** Recall of masked-case outages: a new opening within 3 days of the outage onset, on that unit.
- **Pass, decoupling claim (E1-P).** Ours decoupled minus each *single-stream rule that also alarms on small losses*
  (ours combined, duration rule) is greater than 0 on masked-case outage recall, with the 95 % interval excluding 0.
- **Reported, no verdict.**
  - joint recall (masked outages + steps + control faults), each method against ours;
  - the same against Leloux 1 d and Ali.

## E2 (wind, published prior art): masking inside the duration rule

- **Fleets.** Hill of Towie, Penmanshiel, Kelmarsh (development years), recorded fault stops.
- **Measurements.**
  1. The share of fault stops that begin while a duration-rule alarm is already open, at its published setting.
  2. The duration rule's **major channel alone** (0.6 for 3 days) against the full minor | major stream, both at
     the full stream's false-alarm count: the major-only cut is moved by bisection to that count.
- **Pass, masking in published prior art (E2-P).** Major-only minus full-stream recall is greater than 0 with the
  95 % interval excluding 0, pooled over the three farms.

## E3 (wind): combined against decoupled at equal total openings

- **Fleets.** As in E2.
- **Comparison.** Ours combined against ours decoupled (outage + lasting-loss alarms both running), both scaled by
  one factor k, matched on **all** false openings (both alarm types) to the same target: the duration rule's count.
- **Measure.** Recall of fault stops (strict credit).
- **Reported.** The difference with its interval. No pass rule: on wind, small losses are not labelled.

## E4 and E5 (descriptive, from stored or cheap runs)

- **E4.** The withheld Hill of Towie 2025 year re-scored with fleet-wide folding **on**, keeping the first opening of
  each event, as deployed; P2 recomputed this way.
- **E5.** Energy-weighted recall on wind (lost energy of detected stops / all stops) for the matched comparisons:
  ours outage against the duration rule, Leloux 1 d and our 3-day variant.

## Decision rule for the paper

- **E1-P passes:** the decoupling title stands. The abstract cites E1 as the masking evidence, and E2 if it also passes.
- **E1-P fails:** the paper returns to the trigger story, with decoupling as a design feature only. E2 and E3 are
  reported either way.
- Whatever the result, every run is reported in the manuscript or the supplement, including runs that fail.
