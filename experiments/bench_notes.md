## 0. Status of this evidence, read first

- **Benchmark comparison, NOT a held-out test.** Every fleet below was seen by at least one earlier evaluation (jam, jreal,
  jpv, d5 / e12 / e17). Nothing is tuned here: baselines run at their published / default calibration, our families at the
  configs frozen in the jam and jreal pre-registrations. Cells where a method's config was selected on the fleet are flagged
  `*` (IS) and stay flagged everywhere; `~` (DA) marks earlier development on the fleet's data without selection on these
  labels (section 1 lists them per fleet).
- Protocol and decisions fixed before the runs: `experiments/bench_protocol.md` (commit 7894cc4). Departures, all after
  that commit and all recorded here:
  1. **Aligned competitor set** (`research/baselines.md` section 3) added: `cosmo_pub`, `cambron_ewma`, `papatheou_evs`,
     `ali_peer_index`, `zhao2019` (per-day report), `sign_test` (Gabel); `farouq_pub` is not applicable on daily data (reason
     in section 12). Tier A = competitors, Tier B = positioning (safeband), Tier C = our own mechanisms and baselines (never
     "the best baseline" for a claim about the fleet problem).
  2. **Rolling-quantile window 90** (row `rq_90`), the pick of the pre-registered selection rule on the corrected design run
     (post-hoc erratum in `research/results/jam.md`: RQ-30 was mostly switched off). `rq_sb` was dropped (identical to it).
  3. `fm_frozen` (selected at B in {5, 10}) runs at the eps-equivalent budgets B = 0.83 .. 8.3: a use of the frozen config at
     other budgets, not a retune.
  4. Runs for CARE B / C started after a code-neutral refactor (commit 70567fc vs 4767c07: Cambron / Papatheou statistics
     exposed as functions, covered by the same tests); all runs are clean.
- All false rates are upper bounds (unlabelled real events stay in the false count). Real data are one realisation: no seed
  spread; intervals are unit-blocked bootstraps (2000, seed 0).
- **Reading the ranks.** A cell marked `!` (match not ok: realised openings outside [0.8, 1.25] x target) is ranked on the recall
  it realised. `ali_peer_index` cannot be matched on gap-rich fleets because its silent-day rule alarms on every day a unit is
  silent while its peers report (a floor under the openings), and on Kelmarsh (6 units) it needs >= 6 peers and never alarms.
  `fm_deep` and `safeband` over- or undershoot on several fleets. Section 6 therefore picks the best method among the
  match-ok cells only.
- Label limits: CARE B / C are status labels (service / derating, not faults), LEAD labels are human point labels (all methods
  below 3 % recall: non-discriminating), 7333 outages are median 2 d (most methods below 12 % recall at the matched rate). Both
  groups are reported separately and enter only the "all 10" sensitivity.

## What the benchmark says

### Ranking (core 7 fleets: HoT 2016-19, HoT 2020-24, Penmanshiel, Kelmarsh, PVDAQ 2107, 7333, 9068)

| criterion | best, mean rank | best of ours, mean rank | worst of ours |
| --- | --- | --- | --- |
| (a) rate validity, 4 eps x 7 fleets | fm_library 5.8, fm_frozen 6.1 (18 of 28 cells in band) | fm_frozen 6.1 | amr_sb 11.6 (4 of 28) |
| (b) recall at matched rate, eps = 0.5 | rule_xy 7.1, peers_leloux 7.2, bridges_threshold 8.0 | ticket_controller 10.9 | fm_frozen 23.2 |

- **What wins on PV vs wind.** Recall at matched rate, PV (3 fleets): papatheou_evs 4.7, ali_peer_index 5.0 (flagged: silent-day
  floor), cambron_ewma 5.3, rule_xy 9.0; wind (4 fleets): peers_leloux 4.0, bridges_threshold 5.1, rule_xy 5.8, conformal_pid
  7.9. Rate validity, PV: raw_basic 2.0, fm_fast 3.3, ticket_controller 3.7; wind: fm_deep 3.2, amr_fast 3.8, fm_library 6.1.
  The recall winners are simple peer rules in both domains; the PV winners are the daily-flag competitors (papatheou_evs, ali_peer_index, cambron_ewma), the wind
  winners the multi-day rules (peers_leloux, bridges_threshold, rule_xy). The validity winners are our own loops (fm_*, raw_basic, ticket_controller on PV; amr_fast and fm_deep on wind).
- **Critical-difference analysis (section 5).** Friedman rejects "all methods equal" in every analysis (p < 1e-3), but with k = 15 to
  36 methods and N = 7 fleets the Nemenyi CD is 8.1 (headline recall) to 21.6 rank units (all, validity): in the headline recall
  analysis only the top four (rule_xy 3.8, papatheou_evs 5.1, ticket_controller 5.1, cambron_ewma 5.4) are separated from the
  bottom one (sign_test 14.4); fm_frozen (11.5) is not separated from the top (7.7 < 8.1) nor from the bottom. Rankings,
  not significant separations, are what this benchmark supports.

### What is robust across fleets

1. **No method holds the alarm rate on every fleet.** No method has more than 18 of 28 core cells in [0.5, 1.2] x eps (0.64; fm_library
   and fm_frozen, which get 4 of 4 on each of the three PV fleets and 0 of 4 on Penmanshiel and HoT 2020-24). Every published
   calibration of a competitor is far from its target: at most 6 of 28 cells (rule_xy 6, skomedal_pub 5, cambron_ewma 5, cosmo_pub 4,
   ali_peer_index 4, leloux_pub 2, papatheou_evs 0, zhao2019 0, sign_test 0; farouq_exp reaches 3 of 4 on HoT 2020-24
   and 2 on 9068, farouq_730 none). In their own cumulative false-alarm picture (section 9, core 7 mean, eps = 0.5) the published
   rules end at 3.0 x (cosmo_pub), 3.3 x (cambron), 3.7 x (ali), 5.6 x (leloux) and 6.3 x (papatheou) the eps x t line. This
   is the jam NO-GO (G1) extended to the aligned set.
2. **At a matched rate our adaptive detectors do not detect more.** The best match-ok method beats `amr_fast` and `fm_frozen`
   significantly (paired CI below zero) on 7 of 7 core fleets and `ticket_controller` on 3 of 7 (Kelmarsh, 2107, 9068); on HoT 2016-19, HoT
   2020-24, Penmanshiel and 7333 it is not separated from the best method. This replicates jam G2 and jreal J3 on a common set of 7
   fleets and about 25 competing methods, and adds that the winners differ by fleet (bridges_threshold on HoT 2016-19,
   bridges_threshold / daily_z tied on Penmanshiel, aci on HoT 2020-24, cambron_ewma on Kelmarsh, 7333 and 9068, rule_xy on 2107): no single competitor is "the" baseline.
3. **The in-sample flag does not rescue ours.** Mean recall rank on the core fleets where the config was selected (IS) vs not:
   amr_fast 17.8 vs 16.1, amr_sb 13.7 vs 18.5, ticket_controller 9.5 vs 11.9, stack_fast 11.5 vs 14.8, rq_90 14.0 vs 24.0,
   fm_frozen 15.0 vs 24.6. Five of six are better in-sample, none reaches the top five on IS fleets: the shortfall is not a transfer failure.
4. **Duration matters more than the method class** (section 7, pooled core 7, matched rate). One-day episodes: only instant rules
   see them (ali_peer_index 0.43, papatheou_evs 0.22, leloux 0.20; rule_xy 0.01, ticket_controller 0.04, amr_fast 0.01,
   fm_frozen 0.005). >= 7-day episodes: rule_xy 0.73, rq_90 0.59, fm_deep 0.56, amr_fast 0.51, ticket_controller 0.34, fm_frozen 0.23.
   Median TTD 0 to 4 days, P90 2 to 14 days, our families at the slow end (amr_fast median 4 d, fm_frozen P90 9 d).
5. **Ceilings come from the labels.** 7333 (outages median 2 d): every method except ali_peer_index (silent-day rule) is <= 0.12 recall
   at the matched rate; LEAD <= 0.035 and CARE B / C <= 0.13 on the match-ok cells. Differences between methods on these sets
   are small in absolute terms even when they rank differently.
6. **Transferred metrics agree with the matched-rate picture** (section 9): the methods with the best NMDD (ali_peer_index 0.53,
   leloux 0.535, papatheou_evs 0.536) buy it with 3.7 to 6.3 x the false-alarm line; the methods that stay under the line
   (aci 0.01, martinez_gil 0.06, conformal_pid 0.07, farouq_exp 0.42, cosmo 0.47, fm_fast 0.54, ticket_controller 0.58, stack_fast 0.60,
   fm_library 0.70, fm_frozen 0.70) have NMDD 0.91 to 1.0. Gabel's
   `sign_test` at alpha = 0.01 on daily data never alarms (its bound needs 5-min aggregates), as recorded in its docstring.
7. **Ali protocol on open hourly PV (section 11; "Ali protocol on fleet X", not a reproduction).** `ali_peer_index` is first on AP on 2107
   (0.307 unmasked / 0.296 masked, chance 0.044) and 7333 (0.406 / 0.283, chance 0.010), our `amr_fast` statistic first on 9069
   (0.165 vs 0.151 / 0.125, chance 0.026) and second or third elsewhere (0.260, 0.253). Without the outage kind (a missing
   row, which only the silent-day rule can alarm; our statistics score 0 on it by construction), `AP_nonoutage` ranks the
   same on 9069, and on 2107 / 7333 `amr_fast` (0.266, 0.260) is ahead of the masked proposed index (0.259, 0.247) and behind
   the unmasked one (0.270, 0.368). Day precision is the clearest difference on 2107: amr_fast 0.43 against 0.15 for the Ali index.
   `zhao` scores 0 alarms on all three fleets and `papatheou` on 2107 and 9069: their 99th-percentile threshold sits on the tie mass (full outages give a deficit of
   exactly 1, LAI ties), the strict `>` of the harness leaves nothing above it (the harness code is unchanged).
8. **ADT_delta (Skomedal protocol on 9069, section 10; not a reproduction).** At the matched rate the fixed-n adaptive rules react to a
   step within 4 to 8 days at every size delta (amr_fast 4 to 7, amr_sb 5 to 8, fm_frozen 3 to 8 apart from one 90-day cell at delta = 2), with
   7 to 16 % of the strings never detected in the follow-up (the model absorbs the new level); the CUSUM of Skomedal (matched) needs 76 days at delta = 1, 38 at 5, 18 at 10, 3.5 at 50; the published
   `skomedal_pub` calibration is slower (104, 113, 50, 8 days; 22 % undetected). The adaptive rules therefore win on ADT at small delta, at
   the price stated in finding 2. Read ADT with the FN column and the matched false rate: an alarm already open at the onset counts
   as zero delay.

### Not robust or not supported

- The rate-validity ranking depends on the domain: our loops hold the rate on PV (4 of 4 cells on all three PV fleets) and fail on
  wind (0 on Penmanshiel and HoT 2020-24 for fm_*).
- Any statement about `ali_peer_index` on the matched ranking rests on `!` cells (5 of 10 fleets not matched).
- Kelmarsh (6 units, 28 episodes) cannot support a significance claim at eps = 0.1 (4.6 expected false alarms).
- Tier B TrADe, gamma-GMM and PyThresh were not run (section 12); Luo 2023, Abdulwahab DDR, reshift not run (no access / implementation).
- The Haneef 2026 and CARE-score protocols are the CARE native-protocol track of another run; this note uses CARE B / C only as
  daily peer fleets.
