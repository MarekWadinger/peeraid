# simple: pre-statement (committed before any run of the simple rule)

> AI working note (`research/AI_USE.md`, not edited here). Not paper text. **EXPLORATORY.** Every fleet used below
> (the unified-benchmark fleets, the SolarEdge case study, PVDAQ 9069 / 7333) has been seen before in earlier runs of
> this repository; nothing here is held out, and no result of this study is a confirmatory test.

## Method (`src/anomalydetection/simple_rule.py`, `simple_rule`)

1. d_t,i = y_t,i / median_{j in G(i)} y_t,j - 1, the same-day peer median (`peer.peer_residuals`, low-energy gate on;
   NaN days hold all state).
2. Protected adaptive baseline b_t,i = median of the unit's valid d over its last W valid, **not-alarmed** days before
   t (frozen while alarmed). Warm-up: the first W valid days of the history (all learned, no alarm may open); if the
   history has fewer than W valid days, the warm-up is the whole history and the baseline uses the days available
   (at least n).
3. x_t,i = d_t,i - b_t,i.
4. OUTAGE opens an episode if x < -D_big on any valid day. PERSISTENT opens one if the median of x over the last n valid
   days is < -D_small.
5. The episode closes when that n-day median is >= -D_small/2 AND x >= -D_big on that day.
6. One alarm episode per (unit, open-close); the opening rule is recorded.

## Defaults, fixed before any run (not tuned)

W = 90 valid days, D_big = 0.5, D_small = 0.05, n = 7: physical, industry-style choices (a 5 % persistent loss over
a week, a 50 % outage on one day). Comparators run at their own frozen / published defaults of the unified benchmark
(`bench_core`): rule_xy (x = 0.2), peers_leloux, amr_fast (`fast|W30|fz1|xs1|n5|m7`, eps = 0.5), ticket_controller
(`block|g1|kmin1|kmax5|n2|od7` on `daily_z`, eps = 0.5).

## Hypotheses

- **H1 (static offsets).** On fleets with static unit offsets, the simple rule opens fewer false episodes than rule_xy at
  its default. *Offset fleet* (label-free, from the history only): at least 10 % of the monitored units have
  |median of their gated history peer residual| >= 0.05. Measure: false openings per unit-year, raw and exempt
  (`jam_core.score_tickets` definitions), at defaults, eps-free operating points (the simple rule and rule_xy have no
  eps). Verdict per pooled domain (unit x month block bootstrap, 95 %): supported if the CI of
  (rule_xy - simple) excludes 0 on the positive side for both raw and exempt; refuted if on the negative side for
  either; mixed otherwise. Fleets are also reported singly.
- **H2 (outage recall at matched rate).** At matched realised rate (label-free bisection on D_small with
  D_big = 10 D_small to the target eps = 0.5 openings per unit-year; the same for rule_xy through its x), the simple rule's
  recall on **short** episodes (duration <= 6 days) is not below rule_xy's. Non-inferiority margin 0.05: supported if the
  lower 95 % limit of (simple - rule_xy) is >= -0.05; refuted if the upper limit is < -0.05; mixed otherwise. Per domain
  (wind, PV separately; PV labels are near-circular, outage labels from the data themselves). Overall recall is reported
  too, not a hypothesis. A matched cell counts only if realised openings are within [0.8, 1.25] x target (`ok`); otherwise
  it is reported as not matched.
- **H3 (persistent faults).** On injected faults (PVDAQ 9069 and 7333, seeds 0-19; history 365 days, follow-up the next
  365 days): steps of 10-30 % are detected in >= 90 % of the faults with ADT <= 14 days (5 % steps sit at the threshold
  and are reported without a claim); ramps are absorbed when their slope s is below the theory's bound
  `s_star` = 2 D_small / (W + 1) (`research/theory_adaptive_rule.md`, rolling window of w = W: 2k/(w + 1), k = D_small),
  and opened when s > `s_star`. Supported if both ramp predictions hold in direction (share detected for s > 2 `s_star` higher than
  for s < `s_star`/2); the numbers are reported against s/`s_star`.

## Metrics and protocol

- Unified benchmark fleets: hot_ho, hot_design, penmanshiel, kelmarsh (wind); 2107, 7333, 9068 (PV). One fold per fleet as
  `bench_core.build_fold`; harness code `bench_core` / `jam_core` unchanged, its outputs untouched. Per method: realised
  openings per unit-year raw / exempt, recall (episode), precision, F1, median / P90 delay (jam definitions).
- Block bootstrap: units x calendar months cells resampled with replacement, 2000 resamples, paired across methods on the
  same cells.
- SolarEdge case study (`research/results/case_study.md` protocol: 60 history rows, 154 monitored): openings per
  unit-year, share of openings on strings 1.3 / 1.5 (module share 24.3 %), worst day, worst week (7 data rows),
  module 1.6.7 first alarm and opening rule. Unlabelled. Warm-up caveat: the history has 60 rows, below W = 90.
- Injection: steps 5, 10, 20, 30 % (yield x (1 - depth) from onset, persistent); ramps of 90, 180, 365 days to a final depth
  of 10 % and 30 % (linear, then flat); outages of 1 and 2 days with yield 0; onset random in the first 30 monitored days
  (outage onset random in the 365 days). Metrics: ADT (days to first alarm, detected faults), absorbed share (never
  alarmed by onset + duration + 14 d), share of fault days under alarm.
- Sensitivity (reported only as sensitivity, never as headline): W in {30, 90, 180}, D_small in {0.03, 0.05, 0.1} (D_big = 0.5
  fixed), n in {3, 7}.
- Seeds: injection 0-19. The harness methods are deterministic; the bootstrap seed is 0.
