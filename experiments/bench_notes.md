## 0. Status of this evidence, read first

- **Benchmark comparison, NOT a held-out test.** Every fleet below was seen by at least one earlier evaluation (jam, jreal,
  jpv, d5 / e12 / e17). Nothing is tuned here: baselines run at their published / default calibration, our families at the
  configs frozen in the jam and jreal pre-registrations. Cells where a method's config was selected on the fleet are flagged
  `*` (IS) and stay flagged everywhere; `~` (DA) marks earlier development on the fleet's data without selection on these
  labels (section 1 lists them per fleet).
- **Revised after the opponent's required fixes** ([`research/results/bench_fixes.md`](../research/results/bench_fixes.md) lists what changed, old against new). What is
  ours is labelled "ours" next to the field's own criterion: the two-sided band [0.5, 1.2] x eps, the eps grid {0.1, 0.25, 0.5, 1}, the
  oracle ceiling, the unlabelled-event floor, NMDD as we read it and the eps x t pooling are **ours**; the field's criterion is a ceiling on the
  false-alarm rate (section 14) and each competitor's own design rate (section 15). All rankings are **descriptive rankings**.
- Protocol and decisions fixed before the runs: [`experiments/bench_protocol.md`](bench_protocol.md) (commit 7894cc4). Departures, all after
  that commit and all recorded here:
  1. **Aligned competitor set** ([`research/baselines.md`](../research/baselines.md) section 3) added: `cosmo_pub`, `cambron_ewma`, `papatheou_evs`,
     `ali_peer_index`, `zhao2019` (per-day report), `sign_test` (Gabel); `farouq_pub` is not applicable on daily data (reason
     in section 12). Tier A = competitors, Tier B = positioning (safeband), Tier C = our own mechanisms and baselines (never
     "the best baseline" for a claim about the fleet problem). The set was fixed in [`baselines.md`](../research/baselines.md) (commit 197d4f2) after the jam,
     jreal and case-study outputs on these fleets had been seen and before the first full `bench_*` run (started after commit 4767c07);
     a smoke run of the harness exists but was not committed, so its timing cannot be verified from git.
  2. **Rolling-quantile window 90** (row `rq_90`), the pick of the pre-registered selection rule on the corrected design run
     (post-hoc erratum in [`research/results/jam.md`](../research/results/jam.md): RQ-30 was mostly switched off). `rq_sb` was dropped (identical to it).
  3. `fm_frozen` (selected at B in {5, 10}) runs at the eps-equivalent budgets B = 0.83 .. 8.3: a use of the frozen config at
     other budgets, not a retune.
  4. Runs for CARE B / C started after a code-neutral refactor (commit 70567fc vs 4767c07: Cambron / Papatheou statistics
     exposed as functions, covered by the same tests); all runs are clean.
- All false rates are upper bounds (unlabelled real events stay in the false count; section 18 estimates their floor). Real data are one
  realisation: no seed spread; intervals are unit-blocked bootstraps (2000, seed 0; 10000 in section 17).
- **Reading the ranks.** A cell marked `!` (match not ok: realised openings outside [0.8, 1.25] x target) is ranked on the recall
  it realised. `ali_peer_index` cannot be matched on gap-rich fleets because its silent-day rule alarms on every day a unit is
  silent while its peers report (a floor under the openings), and on Kelmarsh (6 units) it needs >= 6 peers and never alarms (not
  applicable there). `fm_deep` and `safeband` over- or undershoot on several fleets. Methods that cannot alarm (`farouq_730`,
  `sign_test`: zero openings on at least 5 of 7 core fleets) are not ranked and are left out of every Friedman / Nemenyi analysis.
- **Label limits.** Wind labels (HoT, Penmanshiel, Kelmarsh) come from independent status / fault logs. PV labels (2107, 7333, 9068)
  are derived from the production signal (unit below 1 % of the peer median, or missing, while the fleet produces): near-circular for
  peer-comparison rules, so PV recall rankings are reported separately and carry no claim about real faults. CARE B / C are status
  labels (service / derating, not faults), LEAD labels are human point labels (all methods below 3 % recall: non-discriminating), 7333 outages
  are median 2 d. CARE and LEAD enter only the "all 10" sensitivity. LEAD is a buildings data set.
- **CARE native protocol** ([`research/results/care_native.md`](../research/results/care_native.md)): competitor baseline re-run, published value not reproduced. The
  AE re-run scores 0.607 +- 0.007 on v6 (0.618 on v2, 0.605 on v1) against the published 0.66 (gap unexplained); our fleet-peer methods reach a pooled
  best of 0.498 (`leloux`) at 0.5 false alarms per unit-year, below the AE and about the random level (0.513): peer methods below it under CARE's
  protocol. Caveats (care_native.md section 4): only 60 of 95 datasets are runnable (anonymised clocks; the peer clock is our reconstruction);
  the AE sees hundreds of channels of its own turbine, ours one power proxy; the AE operating point is far more alarm-prone (24.4 of 50 normal events
  alarmed against 0-7); operating points were not matched; 95 events from 36 turbines, so 0.02 is inside the interval; farm C's AE threshold uses
  status-derived labels. `amr_*` and `ticket_controller` were selected on CARE B / C daily status labels: **in-sample** there.

## What the benchmark says

### Ranking (core 7 fleets: HoT 2016-19, HoT 2020-24, Penmanshiel, Kelmarsh, PVDAQ 2107, 7333, 9068), descriptive

| criterion | first by mean rank | best Tier A competitor | note |
| --- | --- | --- | --- |
| rate validity, band and grid OURS (4 eps x 7 fleets) | fm_library 5.8, fm_frozen 6.1 (18 of 28 cells; oracle expects 23.9) | skomedal_eps 10.1 (8 of 28) | one-sided: 11 methods <= eps in 28 of 28 cells, 5 of them near-blind or unable to alarm (section 14) |
| recall at matched rate, eps = 0.5 | rule_xy 7.0, peers_leloux 7.1, bridges_threshold 7.8 | rule_xy 7.0 | Tier C rows (peers_leloux, bridges_threshold, conformal_pid) are mechanism / own baselines, not "best baseline" |

- **Domain split (S1).** Wind (4 fleets, independent labels): peers_leloux 4.0, bridges_threshold 5.0, rule_xy 5.8 (best Tier A), conformal_pid 7.8; with the two
  HoT fleets merged (3 blocks): peers_leloux 3.2, bridges_threshold 5.0, rule_xy 5.5. PV (3 fleets, near-circular labels): papatheou_evs 4.7, ali_peer_index 5.0 (not rate-matched
  in 2 of 3 fleets), cambron_ewma 5.3. Rate validity, PV: raw_basic 2.0, fm_fast 3.3, ticket_controller 3.7; wind: fm_deep 3.2, amr_fast 3.8, fm_library 6.1.
- **Critical-difference analysis (section 5, methods that cannot alarm removed).** Friedman rejects "all methods equal" (core 7, recall: chi2 67.6, p = 2e-5, 28 methods), but the
  Nemenyi CD is 16.3 rank units: **3 of 378 pairs** are separated (`skomedal` matched, 25.0, from rule_xy, peers_leloux, bridges_threshold). In the 13-method headline set
  (our families + Tier A, CD 6.9) 5 of 78 pairs are separated (fm_frozen 10.6 and skomedal 12.1 from rule_xy 3.6). The two HoT fleets are the same turbines: merged, or with either dropped,
  rule_xy and peers_leloux stay first and second (mean ranks 7.1 / 7.2 merged, 7.2 / 7.8 without 2016-19, 6.5 / 7.2 without 2020-24; section 17). This is a descriptive ranking.

### What survives, shrank or fell (numbers in [`bench_fixes.md`](../research/results/bench_fixes.md))

1. **Rate: the two-sided hold is not met by anyone, but the field's criterion is a ceiling.** Under our band the best is 18 of 28 cells against an oracle expectation of 23.9
   (0.75 of the ceiling; 17 of 27 resolvable cells; Kelmarsh at eps = 0.1 is unresolvable, 4.6 expected false alarms). Under the field's one-sided criterion, ticket_controller, stack_fast, fm_library,
   fm_fast, conformal_peer, farouq_exp hold the false rate <= eps in 28 of 28 cells (fm_frozen 27, v1_od7w 27), by under-spending (ticket_controller: jam held-out openings 0.87 to 0.91 of eps; mean nominal recall 0.19 at eps = 0.5). The rate can
   be held below the target; the cost is detection.
2. **Published calibrations against their own design rates (F2), pooled false openings per unit-year over design.** Papatheou 1.02 (at its design 3.65 / uy), Ali 0.68 (below, 6 fleets), Leloux 3.3,
   Cambron 6.2 (implied rate 0.41 / uy: Cambron publishes none), COSMO 14 (0.1 / uy), Skomedal 274 (0.001 / uy; our `skomedal_pub` is the surrogate 'zero replayed false tickets on the history', not the 10-year rule). The earlier
   "3-6 x the eps x t line" was scored at our eps = 0.5 and does not hold as a statement about their design rates: it becomes 0.7-1.0 x for Ali and Papatheou and 3-274 x for the others. Not applicable:
   sign_test, farouq_730 / farouq_exp, zhao2019 (no rate target or cannot alarm), rule_xy (no stated target), ali on Kelmarsh.
3. **At matched rate our adaptive detectors are not better than simple peer rules, with Holm correction (section 17).** Wind: `amr_fast` 0.167 is **not** separated from leloux (0.219), cosmo (0.159), ali_peer_index (0.141) or skomedal (0.089; p Holm 0.22);
   only rule_xy (+0.104 [0.065, 0.143]) and our own ticket_controller (+0.093) separate from it, and both separate from fm_frozen. PV (near-circular labels): ali_peer_index beats amr_fast by +0.308 and rule_xy by +0.085, amr_fast beats skomedal by +0.102. So the claim
   shrinks from "simple peer rules detect best" to "one 3 / 7-day peer-median rule (rule_xy) out-detects the adaptive model and the fleet monitor on wind; the other competitors do not separate from them".
4. **Masking (F3, section 16).** The earlier ACI / PID evidence (share of fault days alarmed 0.000 / 0.016, ramp + long recall 0.000 / 0.185 at eps = 0.5) came from starving the point-level loops. With the level set by the renewal formula the share of fault days alarmed is
   0.805 (ACI) and 0.743 (PID) and recall 0.889 / 0.910, against ticket_controller 0.815 / 0.952: **no masking at eps = 0.5** (fault-day load h_pt / eps = 26, event load h_open / eps = 0.05). Masking appears only as the load grows: at eps = 0.1 (h_pt / eps = 130) the share falls to 0.302 (ACI),
   0.441 (PID), 0.389 (ticket_controller), 0.586 (history-calibrated open loop); the null-calibrated open loop keeps 0.942 but opens 9.0 x eps, so alarm volume and masking are not separable there. Synthetic, one fleet, 20 seeds. On the real fleets h / eps at eps = 0.5 is 1.2 to 2.4 on six of seven (7333: 0.47).
5. **Duration (S8, section 22).** For n-run rules recall at 1-2 days is near zero by construction (on-delay n = 2-5); for instant rules (n = 1) recall does not rise monotonically with length (leloux 0.20 at 1 d, 0.21 at 7-13 d). Reworded: recall falls with episode length relative to the method's on-delay n; label type confounds it.
6. **The in-sample flag does not rescue ours.** Mean recall rank where the config was selected (IS) vs not: amr_fast 17.8 vs 16.1, amr_sb 13.7 vs 18.5, ticket_controller 9.5 vs 11.9, stack_fast 11.5 vs 14.8, rq_90 14.0 vs 24.0, fm_frozen 15.0 vs 24.6 (computed before the fixes and not recomputed after dropping the cannot-alarm methods).
7. **Counter-findings that favour adaptation (S6, section 20).** ADT on 9069 at delta = 1: amr_fast 7.0 d and amr_sb 7.6 d (4 to 8 d over every delta) against 76.6 d for the matched Skomedal CUSUM and 103.5 d for skomedal_pub (but ticket_controller needs 115.5 d, and 7 to 16 % of strings are never detected by the adaptive rules);
   jpv ramp + long recall +0.230 [0.151, 0.316] over the raw-z loop (not over v1_od7w, which has 0.880 against our 0.864); Ali protocol on 9069: amr_fast first on AP (0.165 against 0.151); 2107 day precision 0.43 against 0.15 (Ali first on AP there, 0.307 against 0.260).
   Summary: adaptive models catch small or slow injected faults faster but miss short real stops.
8. **Ceilings come from the labels (S2, section 18).** 7333 (outages median 2 d): every method except ali_peer_index (silent-day rule) is <= 0.12 recall at the matched rate. The label-free unlabelled-event floor (ours, excess over a chance null) is 0.24 to 0.51 per unit-year on wind, 0.50 to 2.19 on PV: it
   exceeds 1.2 x eps in 15 core cells (HoT 2016-19 / 2020-24 at eps <= 0.25, Penmanshiel and Kelmarsh at 0.1, 2107 at <= 0.5, 9068 at <= 0.25, 7333 at every eps), so those cells are unresolvable by the labels: a method passes them by missing events several detectors agree on.
9. **Transferred metrics** (section 9; NMDD and the eps x t pooling are our readings of Farouq, ours): the methods with the best NMDD buy it with more alarms; Gabel's `sign_test` at alpha = 0.01 on daily data never alarms.
10. **Ali protocol and ADT (sections 10, 11; protocols on open fleets, not reproductions).** As in section 20.

### Not robust or not supported

- The rate-validity ranking depends on the domain: our loops hold the band on PV (4 of 4 cells on all three PV fleets for fm_library / fm_frozen) and fail on wind (0 on Penmanshiel and HoT 2020-24).
- Any statement about `ali_peer_index` on the matched ranking rests on `!` cells.
- Kelmarsh (6 units, 28 episodes) cannot support a significance claim at eps = 0.1 (4.6 expected false alarms; marked unresolvable wherever 18 of 28 is quoted).
- Every Tier A competitor is an approximate port (sections 19 and 21): 3 sensitivity rows were run, 10 deviations are listed as not varied.
- Tier B TrADe, gamma-GMM and PyThresh were not run (section 12); Luo 2023, Abdulwahab DDR, reshift not run (no access / implementation).
