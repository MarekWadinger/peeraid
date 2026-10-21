# jpv pre-registration: PV injected-fault evaluation for the journal decision (J1, J2, J4, PV part of J7)

AI working note (`research/AI_USE.md`). Committed before the first held-out run. Criteria are those of
`research/JOURNAL_DECISION.md`, not moved. Anything run after this note with another configuration is labelled post-hoc.

Code hash of the runs: the parent of this commit, `7c18ab8` (contains `82f0a7c`, the deep-priority fix, and the
fleet_monitor of `feat/safeprocess-2027`). Each run's `meta.json` records its own commit and a clean dirty flag.

## Method and frozen configuration

`anomalydetection.fleetmon.fleet_monitor`, library call, groups = combiner ("string"), feature "Values", all other
arguments at library defaults except:

| argument | frozen value |
| --- | --- |
| scheme / merge | `merge` / `evalue` |
| split (merge weights over fast, yoy, anchor) | (0.5, 0, 0.5) |
| k_max | 6 |
| off_delay | 7 |
| kappa | 0.5 |
| deep_priority | False |

Selected by `experiments/jpv_summarise.py design` on the DESIGN folds (runs `results/jpv_design_{se_syn,p9069,p2107}`,
commit `72477dd`, clean): 96 grid points (scheme {split, merge-evalue, merge-min}, split weights 4 options, k_max
{5, 6, 8}, off_delay {3, 7}, deep_priority {F, T}, kappa 0.5), B in {5, 10}. Objective as fixed in SPEC9: maximise the
fleet-equal mean fold EWR (std and stress averaged, over B) subject to pooled annual load <= 1.0 B in every fold,
scenario and B; ties within 0.005 EWR go to the simpler configuration.
**No grid point met the load constraint on every fold** (2107 folds 2023 and 2024 break it for every merged/split
point). The fallback, fixed in the code before the grid ran, is the point with the fewest violated cells (2), then the
objective. deep_priority = True points have higher EWR (about 0.60-0.66) but break the load constraint by up to 5.5 x B
(deep openings are unbudgeted), so none is selected. Design uses seeds 0-4 (deviation from seeds 0-9, compute).
Rolling origin, history <= 2 years, one calendar year monitored (the last 9069 fold 2021-01..2022-07).

## Held-out data and protocol

PVDAQ 9069 fresh inverters (`heldout_9069_newinv`), 1461 days x 222 strings, 2017-01-01..2020-12-31, 19.5 % missing.
Strings with >= 50 % valid days kept, groups = combiner. History = 2017 (the yoy reference and the anchor reference come
from it), monitored 2018-2020; strictly causal forward pass; no recalibration. E12 protocol: real events found by the
fixed rule `e12_heldout._pvdaq_events` are set to NaN, then episodes are injected, seeds 0-29:

- `std`: `inject_pv_episodes`, faulty share 0.04 (E12), primary for J2 (EWR).
- `stress`: `inject_stress_episodes` with counts ramp = long = round(0.02 N), seasonal = round(0.03 N); the seasonal
  winter pattern (Nov-Feb) is unlabelled, every ticket on those units is false (J4).
- `std12` (supplement, seeds 0-9, separate run `jpv_heldout_std12`): faulty share 0.12; reported, never replaces `std`.

Budgets B in {2, 5, 10}; verdicts at B in {5, 10}; B = 2 reported only.

## Baselines (label-free, same causal pass, same masking/injection)

`rule_xy`, `peers_leloux`, `daily_z` (E15), `conformal_peer` (peer.py, E12 window rule), raw-z basic closed loop
(`ratectl_robust` `ControllerSpec()`, key `rawz_basic`), `v1_od7w`, Skomedal-style (`skomedal_baseline`, variant
"replay"), `fast_only` = `fleet_monitor(channels fast, split, k_max 8, off_delay 7)`. The Direction 5b multi-channel
reference (`mtrf_*`) is NOT run (its code is tied to its own pipeline; not cheap).
Each method is reported (a) at its label-free default for B (rule_xy, peers_leloux: published defaults, budget-free),
(b) load-matched: the method's knob is bisected so its total ticket count on the same case equals fleet_monitor's
(`jpv_core.match`: closest count; no labels). A match is "valid" if the pooled count is within +-10 % of ours;
invalid matches (e.g. a loop that cannot open that many tickets) are excluded from "best baseline". J2/J4 comparisons use (b).

## Metrics

Total tickets per 100 unit-months / B (whole period, per calendar year, per seed range), worst full calendar month,
false tickets per 100 unit-months, EWR (strict, lag 2 d, grace 2 d, `ticket_metrics`), episode recall by class, TTD
median / P90, tickets on seasonal-pattern units, loop excess vs its deterministic bound. Unique units are counted once.

## Tests (as written in JOURNAL_DECISION.md, made precise)

- **J1** pass if, at B = 5 and B = 10, in both `std` and `stress`: pooled realised total load <= 1.2 B for the whole
  monitoring period AND for each calendar year (2018, 2019, 2020); and the worst full calendar month (mean over seeds)
  <= the Poisson envelope M + z_(1-1/m) sqrt(M) (mean over seeds; M = realised mean monthly count, m = 36 full months).
  Both the load and the month condition are reported separately.
- **J2** (i) at B = 5 and 10, `std`: d = EWR(fleet_monitor) - EWR(best valid load-matched baseline) with the best baseline
  = highest pooled held-out EWR (selected on the held-out, conservative). Non-inferior iff the lower bound of the 95 %
  bootstrap CI of d is > -0.02. (ii) at B = 5, 10, `stress`: recall over ramp + long episodes of fleet_monitor >= that of
  `rawz_basic` load-matched (point estimate; CI reported).
- **J4** `stress`, matched load: (false tickets on seasonal-pattern units of fleet_monitor) / (those of `rawz_basic`)
  <= 0.5 (point estimate pooled over seeds; "firm" if the CI upper bound <= 0.5). Ratios against other baselines and
  against the defaults are reported.
- Reading rule: an interval wider than the margin is "inconclusive / underpowered", never "pass".

## Statistics

Paired bootstrap, 2000 resamples, `numpy.random.default_rng(0)`, two levels: seeds with replacement, then within each
drawn seed the (seed, unit) clusters of its episodes; statistic = pooled lost-energy-weighted EWR difference (or
episode-detected share). J4: seed bootstrap of the ratio of sums.

Power note. A pilot (post-hoc style, design data, not held-out): the frozen configuration vs. the best matched baseline
on PVDAQ 9069 design folds 2019 and 2020, `std`, seeds 0-9 each (76 scored episodes): d = -0.006 at B = 5 and -0.007 at
B = 10, CI half-width about 0.020. The held-out has about 6-7 scored episodes per seed, so seeds 0-29 give about 200
episodes and an expected half-width about 0.012. Non-inferiority (lower bound > -0.02) is then reachable only if the true
d is above about -0.008; a wider interval is read as underpowered. Held-out seeds 0-29 (not 0-9): more independent
injections into the same fleet, the injection share stays at the E12 value.

## Not in scope here

J3 (real labels), J5 (theorem), J6 (review), the non-PV and wind fleets of J7. PV part of J7: fleets with injected
evaluation here = PVDAQ 9069 (design + held-out), PVDAQ 2107, SolarEdge, plus synthetic S (design only).
