# bench protocol: unified benchmark, every method on every labelled fleet (AI working note)

AI working note ([`research/AI_USE.md`](../research/AI_USE.md), not edited here); not paper text. Committed BEFORE any bench run.
Closes the gap "no cross-frame ranking" of the earlier benchmark table (superseded by [`research/results/bench.md`](../research/results/bench.md)): the jam and the jreal method sets ran
on different fleets; here both run on the same fleets, same fold, same scorer.

## Status of the evidence (stated plainly)

This is a **benchmark comparison, not a held-out test.** Every fleet below has been seen by at least one earlier
evaluation (jam, jreal, jpv, d5/e12/e17 runs), and four of the six jam/jreal design fleets were used to select configs.
Nothing is tuned here: baselines run at published / default calibration, our families at the configs frozen in the
jam and jreal pre-registrations. Cells where a method's config was selected on the fleet are flagged `IS` (in-sample)
and stay flagged in every table; `DA` (design-adjacent) marks earlier development or evaluation on the fleet's data
without selection on these labels (`bench_core.flag`).

## Fleets (history = the loaders' cut, one causal forward pass, units with >= 30 valid history days)

| fleet | domain | labels | history | group in ranking |
| --- | --- | --- | --- | --- |
| hot_ho: Hill of Towie 2016-19 | wind | fault (SCADA stop cause) | 2016 | core |
| hot_design: Hill of Towie 2020-24 | wind | fault | 2020 | core |
| penmanshiel | wind | forced-outage status >= 24 h | first year | core |
| kelmarsh | wind (6 units) | same | first year after the burn-in | core |
| 2107 | PV | outage (zero-output production days) | 2017-11..2018-10 | core |
| 7333 | PV | outage | first year | core |
| 9068 | PV | outage | first year | core |
| care_b2, care_c2 | wind | status >= 2 d (service / derating, NOT faults) | 120 days | status (reported separately) |
| lead | buildings | human point labels | 120 days | breadth (reported separately) |

Core fleets (7) enter the cross-fleet ranking and the critical-difference analysis; status and breadth fleets are
reported separately and enter a sensitivity ranking over all 10.

## Methods

Our families (frozen configs, `bench_core` constants): `amr_fast`, `amr_sb`, `ticket_controller`, `fm_frozen`
(`jreal_core.FM_FROZEN`), extra `stack_fast`. Secondary fleet_monitor rows: `fm_library`, `fm_deep`, `fm_fast`.
Baselines at published / default calibration: `leloux_pub` (k = 3, 0.3 %), `skomedal_pub` (10-year rule), `cosmo`,
`safeband_pub`, `rule_xy` (defaults), `peers_leloux` (defaults); budget-defined as implemented: `aci`, `conformal_pid`,
`shin_cfar`, `martinez_gil`, `bridges_threshold`, `raw_basic`, `v1_od7w`, `daily_z`, `conformal_peer`. At the eps-mapped
level (where the method has one): `leloux_gauss`, `skomedal_eps`, `cosmo` / `cosmo_std` (alpha = r*), `farouq_730`,
`farouq_exp` (level r*), `safeband_eps`, `rq_30` (Abdulwahab rolling quantile; `rq_sb` is identical to it and dropped).
Not run (no implementation or access; unchanged from the jam / jreal notes): Luo 2023, Abdulwahab DDR selector, reshift,
PyThresh, Perini et al., EVT / SPOT, fleet conformal + BH.

Duplicate: the jreal `skomedal` replay is the same code path as jam `skomedal_eps`; it is run once.

## Budget unit

eps in {0.1, 0.25, 0.5, 1.0} false-alarm-equivalent openings per unit-year; budget-type methods get
B = 100 eps / 12 tickets per 100 unit-months (`jam_core.budget_of`). The jreal budgets B in {2, 5, 10} are not used (so
`fm_frozen`, selected at B in {5, 10}, runs at B = 0.83 .. 8.3: a use of the frozen config at other budgets, not a retune).

## Metrics

Event-level false-alarm rate per unit-year, raw and exempt (exempt = openings on unlabelled commanded / grid /
environment / unavailable stops dropped where a status log exists: HoT 2016-19, HoT 2020-24 (built here with the same
`hot_exempt` rule), Penmanshiel, Kelmarsh; none on PV, CARE, LEAD, where exempt = raw); day-level FAR; episode recall,
precision, F1 (precision = true openings / openings); MAR, average alarm delay (AAD); TTD median / P90 (days, detected
episodes); recall by duration bin (1 d, 2-6 d, >= 7 d). All false rates are upper bounds (unlabelled real events stay in X).
Real data are one realisation: no seed spread; intervals are unit-blocked bootstraps (2000 resamples, seed 0).

**Rate validity** (a): at each eps in the grid, a method's cell is valid if exempt false rate / eps is in [0.5, 1.2]. A
method's validity score = number of valid cells of 4 per fleet; ties broken by the median absolute log ratio
log((n_false_exempt + 0.5) / (eps unit-years)) over the 4 cells (as jam G1). Methods with one published operating
point (`leloux_pub`, `skomedal_pub`, `safeband_pub`, `rule_xy`, `peers_leloux`) are scored at that point against each eps.

**Detection at matched rate** (b): every method with a knob is bisected, without labels, on its knob (threshold,
alpha, h multiplier, quantile, or budget B) to the realised total opening count closest to eps x unit-years (ties:
fewer). A cell is `ok` if the count is within [0.8, 1.25] x target; non-ok cells are kept and flagged (undershoot
favours nobody, overshoot favours the method). Methods whose knob cannot reach the target are shown, never dropped.
Primary eps = 0.5 (as jam); the mean over the four eps is a sensitivity. Paired bootstrap blocked by unit (2000) of
recall(reference) - recall(method) at matched rate, references `amr_fast`, `ticket_controller`, `fm_frozen`.
Matched rows per family share one row: `leloux` (= leloux_pub / leloux_gauss), `skomedal`, `safeband`; `cosmo_std` is
the same alarm set as `cosmo` under rescaling and is not matched separately.

**Ranking**: mean rank over fleets of (a) validity score and (b) recall at matched rate (eps = 0.5); ties = average
rank; per domain (PV 3 fleets, wind 4 fleets) and over the 7 core fleets. Friedman test and Nemenyi critical difference
(alpha = 0.05, q from the studentised range) over the 7 core fleets (all methods have every fleet). The CD figure is a
script output (vector). With k methods and N = 7 fleets the CD is wide: a non-significant Friedman / overlapping bars is
the expected, and reported, outcome.

## Environment

Project `.venv` (uv; `jam_engine` has no river / safeband dependency). One run per fleet:
`make experiment EXP=bench_<fleet>`. Runs must be clean (`git_dirty` false) to be reported.
