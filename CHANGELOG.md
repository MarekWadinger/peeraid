# Changelog

This changelog is maintained automatically by [commitizen](https://commitizen-tools.github.io/commitizen/) on version bumps.
Entries above `v0.1.0` are generated from [Conventional Commits](https://www.conventionalcommits.org).

## v1.1.0 (2026-12-14)

### Feat

- manuscript in 12 pt Times with numbered Vancouver references

## v1.0.0 (2026-11-30)

### Feat

- deficit-day bins at the 2.2 false-alarm budget
- long-stop analysis at a fixed false-alarm budget
- power-limit filter variant and summary for the native-input runs
- competitors on native inputs and forward budget dispersion
- prospective matching and re-tuning experiment
- symmetric matching and long-stop experiments
- forward budget calibration experiments
- attribution of the exempt false alarms
- low-energy gate variants and two-day trigger
- per-farm one-day versus three-day trigger comparison
- how-stops-ended and label-free analyses
- Hill of Towie label-rule sensitivity
- tables and summary for the masking-cost runs
- deficit days of the 2025 stops
- masking cost across budgets for PV and wind
- withheld re-matched bootstrap inputs
- PV one-day versus three-day trigger sweep
- wind masking analysis at the separate monitor's cost
- finite-length step analyses on PV and wind
- withheld 2025 post hoc analysis
- whole-monitor match and PV analyses
- wind analyses, decoupling runs and manuscript update
- decoupling run on the withheld 2025 year with event folding
- decoupling experiments for PV and wind
- second-stage analyses on development data
- development and withheld analyses with table updates
- trigger-budget experiment and PV and wind analysis runs
- combined-rule scan and summary script
- PV credit rules and CARE analyses on PVDAQ 7333 and 9069
- figure scripts, journal tables and wind analyses
- journal manuscript skeleton, case and operating-curve runs
- withheld Hill of Towie 2025 run and reference-row harness
- analysis plan and dry run for the withheld 2025 year
- withheld Hill of Towie 2025 harness
- option B comparison runs and tuning grid
- clipping gate and off-delay options on the outage alarm
- per-type baselines for outage and lasting-loss alarms
- alarm-duration experiment and baseline-fix summary
- frozen versus rolling baseline for the alarm types
- Hill of Towie false-outage diagnosis
- summary script for the wind workload run
- wind workload experiment for the lasting-loss alarm
- diagnosis of the v6 recall discrepancy
- alarm-type runs at each competitor's false-alarm count
- separate alarm types with PV and wind experiments
- v6 summary script with 2021 method reference row
- pipeline v6 runs on CARE, PV and the three wind farms
- scoring tools, block bootstrap and unit-by-month competitor cells
- simple peer rule with benchmark runs on seven fleets
- script to re-create the 2021 readout of module 1.6.7
- CARE native runs, benchmark fixes and case-study competitors
- CARE native protocol and baseline reproduction
- chance null for event-floor clusters in benchmark fixes
- jam masking re-run with renewal-level adjustment
- unified benchmark runs on 10 fleets and fixed-fold experiment
- Skomedal ADT benchmark and summary script
- aligned competitors for the unified benchmark
- unified benchmark harness and SolarEdge case-study runs
- SolarEdge case-study experiments and jam theory runs
- adaptive-model masking runs
- jam design runs with rolling-quantile baseline and masking
- adaptive-model design experiments and baselines

### Fix

- count the native-input duration rule's minor and major rules as separate events
- count the duration rule's minor and major alarms as separate events
- closed-while-down uses the first clear day

## v0.2.1 (2026-10-20)

### Fix

- keep scale_df minmax working with duplicate column names
- **plot**: accept pandas Series in make_linspace

## v0.12.0 (2026-11-30)

### Feat

- on-delay table rows and deficit-day figure at 2.2 exempt false alarms per turbine-year
- summarise the runs at 2.2 into their own folders
- run the on-delay robustness analyses with the duration rule tuned to a budget
- deficit-day bins at R1's 2.2 budget
- summarise R2 at a fixed budget beside the planned count
- run R2's long-stop fix at a fixed false-alarm budget

### Fix

- guard the module spec in the 2.2-budget experiment wrappers so the pre-push type check passes

## v0.11.0 (2026-11-30)

### Feat

- PeerAID's outage alarm as a row of the earlier benchmark

### Fix

- pass rule_xy_tickets arguments by name so the pre-push type check passes
- count the native-input duration rule's minor and major rules as separate events
- count the duration rule's minor and major alarms as separate events

## v0.10.3 (2026-11-03)

### Refactor

- name the shared experiment modules by what they hold

## v0.10.2 (2026-11-03)

### Refactor

- drop unused figure scripts and table writers
- remove the abandoned experiment lines, their runs and the unused allocation and evidence modules

## v0.10.1 (2026-11-03)

### Fix

- relative paths for experiment data, sibling repos and interpreters

## v0.10.0 (2026-11-03)

### Feat

- our monitor inside Ali's fault-injection protocol on open PVDAQ fleets
- related-peers exploration (peer median over the k most related units; wind, PV, SolarEdge)

## v0.9.0 (2026-11-02)

### Feat

- review 28 summary and post hoc power-limit filter variant for Hill of Towie native inputs
- review 28 experiment (Papatheou, duration rule and Leloux on native inputs)
- review 27 experiment (prospective matching, re-tuning inside the bootstrap)
- review 26 summarise script
- review 26 experiments (symmetric matching, long-stop fix)
- forward budget calibration experiment on the wind farms

### Fix

- review26_r2 closed-while-down uses the first clear day (off-by-one)
- budget_forward summarise reads the gzipped result
- graphical abstract and highlights at full page width in two-column layout

## v0.8.0 (2026-11-01)

### Feat

- experiment review14 (H8 attribution of the exempt false openings of the one-day and three-day arms)
- experiment review13 (H5 gate variants, H6 two-day trigger, H7 label-free deficit days)
- experiment review12 (H4 per-farm one-day vs three-day at opening budgets)
- experiment review11 (H1 how stops ended, H2 label-free notice, H3 per-farm low budgets)
- Hill of Towie merge gap and dominance rule as parameters (defaults reproduce the published labels); G1 experiment
- review7 D1 PV and D2 runs and tables, summarise script
- review7 D2 experiment (deficit days of the 2025 stops)
- review7 D1 experiments (cuts set separately at budgets; outage bracket kept above the alert cut)
- review7 D1 wind experiment (cuts set separately at budgets)
- review6 C3 withheld re-matched bootstrap inputs (experiment)
- review6 C2 PV one-day vs three-day trigger sweep (experiment)
- review6 C1 wind masking at the separate monitor's count (experiment)
- review4 experiments B1 (finite-length steps, PV) and B2 (response-lag energy, wind)
- review3 summarise script (tables into results/review3)
- review3 A5 experiment (withheld 2025, post hoc)
- review3 PV experiment (A3 whole-monitor match, A4 PV and case-study indicators)
- min_hours duration floor on the Hill of Towie fault labels (default unchanged)
- review3 wind experiment (A1 label floor, A2 recoverable energy, A4 wind indicators)
- figures in the manuscript's font (Latin Modern) at caption size, drawn at their printed width

### Fix

- third-round review fixes in the text
- five factual slips from the third fresh review

## v0.7.0 (2026-10-30)

### Feat

- matched-comparison tables bold the higher recall where the 95 % interval excludes zero
- cleaner alarm-load, method and baselines figures
- summary script covers E4
- E4 experiment, withheld 2025 with folding on
- summary script for the decoupling runs
- E2/E3/E5 wind experiment and reflash variant (added after pre-statement)
- E1 experiment, masked PV outage (decoupled vs combined vs competitors)

### Fix

- case-study load per alarm type (1.44 + 4.31 per module-year) with the merged 4.3 notifications defined
- rejoin the PV paragraph split by the cut, one case-study alarm count (final run), credit rule on PV, 'matched to each competitor's count'
- make help prints target names (grep -h; .env in MAKEFILE_LIST prefixed file names)
- Penmanshiel combined-rule floor is 880 (bisection), and T13's 368 false openings are those from its high baseline

## v0.6.0 (2026-10-28)

### Feat

- round-5 experiments M1-M4 (post hoc)
- round-4 reviewer analyses experiments (L1-L9), post hoc
- trigger-budget summary tables and figure; lint-clean experiment
- trigger-budget experiment (1-day and 3-day outage curves)
- on-delay ablation table and graphical abstract showing the trigger finding
- review analyses summariser and combined-rule scan (robustness check added after the first run)
- review analyses PV credit rules, CARE and further competitors experiments
- review analyses wind experiment (on-delay, trivial baseline, combined rule, operating curve)
- graphical abstract with shared guidelines, direct labels and orange for real faults only
- journal figure scripts drawn from the results, run by make journal
- journal extras results, figure scripts and note
- journal extras experiments (operating curve, final-method case study)
- journal first draft and final-method published table
- scripted graphical abstract for the journal, drawn from the option A results
- summarise script for the ESWA 2024 reference row
- ESWA 2024 safeband reference row harness (wind and PV, option A)
- SAFEPROCESS and journal manuscript skeletons with tables from result CSVs (make paper, make journal)

### Fix

- workload ladder adds the per-test peer rule and marks exempt rates and the assumed range; PV report panel titled as a report
- figures name the three-day peer-rule reading; uncited forced-outage rung dropped from the workload ladder
- operating-curve figure from the trigger-budget grid (one curve, one set of numbers), per-test peer rule shown
- PV recall figure from the strict credit rule (same rows as the PV table), slow ramps added
- journal tables per round-4 reviews (final-method CARE and case rows, per-test Leloux row, withheld unmatched row blanked, on-delay loss by stop length)
- workload, PV and wind comparison tables per round-2 reviews; one name per method
- journal figures and tables per the readability audits (names, colours, units, reference rates, labels)

## v0.5.0 (2026-10-25)

### Feat

- post-hoc description of the withheld run (cluster, false alarms by turbine and month)
- withheld-run harness for Hill of Towie 2025 (option A frozen, no 2025 data present)
- option-B comparison runs and tuning grid result (no feasible grid point)
- clipping gate and off-delay on the outage alarm (off by default), option-B experiments
- per-type baselines (outage_baseline, persistent_baseline) for variant D
- alarm-duration experiment
- baseline switch in the types harness and variant C wrappers
- summary script for the wind workload run
- wind workload experiment for the persistent alarm
- add the hot-false-outages diagnosis experiment

### Fix

- repair the margin edit in the hot-false-outages diagnosis
- use the Values frame in the hot-false-outages diagnosis

## v0.4.0 (2026-10-23)

### Feat

- summarise the matched alarm-type comparison and mark failed matches not comparable
- add the run that explains the v6 recall discrepancy; add matched alarm-type runs
- compare the alarm types at each competitor's false-alarm count and pin the v6 recall discrepancy
- record why zero-energy PV outage labels are missed and add the types summary script
- add decoupled alarm types and their evaluation runs
- v6 summary covers the 2021 reference row
- v6 reference row for the 2021 method (method-2021, fitted on history, applied forward)
- v6 summary script (tables, unit x month bootstrap, Holm)
- v6 pipeline experiments (wind, CARE, injected PV, case study)
- SAFEPROCESS paper skeleton on the IFAC template v1.3 (make paper)
- add the simple-rule experiments (benchmark, SolarEdge case, injected faults)
- add the simple fleet rule (adaptive protected baseline, fixed outage and persistent rules)
- report the Leloux multiple on fleets whose floor is below its design rate
- SAFEPROCESS evidence script (two-way bootstrap, tables, figures, manifest)
- unit x month cell run of the published competitors for the two-way bootstrap
- scoring tools (renewal conversion, Poisson oracle) and two-way block bootstrap in src, validated and tested

### Fix

- type the episode helper for any date index
- write CSV and LaTeX only (Markdown copies trip the table lint)

## v0.3.0 (2026-10-22)

### Feat

- run records of bench_fixfold, jam_mask_fix, case_main (competitors added) and the 2021 readout of module 1.6.7
- script to re-create the 2021 readout of module 1.6.7 with the code of the method-2021 tag
- case study adds cambron, papatheou, ali, cosmo_pub and the corrected rolling-quantile requirement
- benchmark fix tables (one-sided criterion, oracle ceiling, own design rates, domain split, Holm tests, floor, sensitivity) and revised notes
- add the CARE note's table script; reproduction config for v6, v2, v1
- add event bootstrap intervals and an events table to the CARE summary
- add the CARE baseline reproduction (care_repro) and the summary script
- add the CARE native protocol (score port, event fleets, care_native runs)
- chance null for the event-floor clusters (random shifts), added after the first fixfold run
- jam_mask_fix, G3 masking re-run with renewal-level ACI and conformal PID over a fault-load grid
- fold-level derived quantities for the benchmark fixes (event floor, episode tables, Tier A sensitivity rows)
- unified benchmark results, 10 fleets x 36 methods, transferred metrics, ADT and Ali protocol tracks, note and critical-difference figures
- tier columns in the benchmark summary
- summary script of the unified benchmark (ranks, Friedman / Nemenyi, transferred metrics, ADT, Ali protocol)
- Skomedal ADT_delta protocol on PVDAQ 9069 for every method, published and rate-matched
- Ali protocol (anomaly4.py at c3c128a) on open hourly PVDAQ fleets with our detectors inside
- aligned competitors (cambron_ewma, papatheou_evs, ali_peer_index, zhao daily report, sign_test, cosmo_pub) and transferred metric scorers
- critical-difference figure script for the unified benchmark
- keep carried-in tickets, story scores and the summary script in the case study
- add the SolarEdge case-study runs (label-free forward pass and injected-fault check)
- unified benchmark harness and protocol (bench_*): every method on every labelled fleet
- jam masking scenario and summaries
- jam held-out evaluation, rolling-quantile baseline and engine tests
- adaptive-model + fixed-rule engines, folds, scoring and design run (jam)
- add Farouq 2022 conformal own-past baseline (farouq_pvalues, farouq_conformal)
- load fresh held-out fleets PVDAQ 7333/9068 and Penmanshiel/Kelmarsh with objective labels
- add Xu FAR/MAR/AAD and episode precision/recall/F1 metrics
- add published alarm-rate baselines on the controller's ticket logic
- add the statistic-agnostic ticket-budget controller
- add held-out run configs and summariser guards for the PV evaluation
- add deep_priority and k_max 5 to the PV design grid
- add held-out run and J-criteria summariser for the PV evaluation
- add journal-decision PV evaluation core and design-grid runs (jpv)
- record the jreal real-label evaluation runs, summary and findings note
- freeze the jreal fleet_monitor config from the extended design grid
- add deep_priority and k_max 5 to the jreal design grid
- add the real-label evaluation run and per-fleet wrappers
- add real-label evaluation core and walk-forward design run (jreal)
- add deep-priority openings to fleet_monitor (theorem rule L_dp)
- add real-label benchmark loaders (PVDAQ 2107, Hill of Towie, CARE, LEAD1.0)
- add fleet_monitor with fast, yoy and anchor channels
- add covered recall and EWR to ticket_metrics
- add the mtrs summary, walk-forward tuning and held-out verdict script
- count false tickets after unit data gaps in the mtrs runs
- add the Direction 5b held-out run configs (PVDAQ 9069 2016-2018)
- add the Direction 5b reshift multi-timescale channel experiment (fast, seasonal, anchor)
- add the multi-timescale design and held-out runs
- freeze the multi-timescale configuration and add the held-out run
- add the multi-timescale safeband experiment (fast, seasonal, anchor channels)
- add the pre-registered mtrf held-out runs (PVDAQ 9069 2016-2018) and verdict
- report the ticket rate after data gaps in the mtrf summary
- add the mtrf design runs, drift diagnostic and walk-forward selection
- add a label-free slow-drift diagnostic for the anchor channel
- add the pre-registered held-out mtrf configs (PVDAQ 9069 2016-2018)
- add the reference multi-timescale experiment (fast, seasonal, anchor channels x fleet budget)
- add a stress-episode injector for slow faults and recurring seasonal patterns
- add CUSUM-based protected update to the d5rs temporal layer
- add Direction 5 reshift temporal layer experiment (ODMDwC innovations x fleet layers)
- add the post hoc Huberised-AR D5 river results
- add the post hoc Huberised-AR D5 river runs
- add D5 river held-out results on PVDAQ 9069 2021-2022
- add D5 river held-out rank-autocorrelation diagnostic
- add the pre-registered D5 river verdict to the summariser
- add D5 river P1 (9069) design results
- add D5 river design results (S, P2) and ramp Monte Carlo
- add D5 river ramp/step masking Monte Carlo
- add D5 river rank-autocorrelation diagnostic results
- add D5 river run wrappers and summariser
- add D5 river evaluation (temporal x fleet layer) and fleet-relative protection
- add D5 river temporal layers and rank-autocorrelation diagnostic
- add combiner validity filter and matched daily_z to the d5sb evaluation
- compact d5sb result rows; add the pre-registered decision rule to the summariser
- store d5sb monthly ticket counts as compact strings
- store monthly ticket counts sparsely; add AR and freeze variants to the d5sb design runs
- add optional AR(1) pre-whitening of the safeband innovations
- add Direction 5 safeband evaluation and design-fleet runs
- add safeband temporal layer core and rank-autocorrelation diagnostic (Direction 5)
- add off-delay, warm start and saturated-day KPI to the robust controller; pre-register addendum runs
- split the P2 run into seed halves (result.json < 500 kB), merge split runs in the summary
- split ratectl_robust S h0 by stress level, match baselines to several controllers
- add ratectl_robust summariser, decision rule and equal-rate-to-controller matching
- add direction 4 robust rate-control experiment (latched, leaky/dead-band, trimmed variants)
- add Skomedal-style baseline runs (P1 design, held-out P2 2107) and summary
- add the Skomedal-style history-calibrated baseline experiment (P1 design run)
- add the Skomedal k-sensitivity results and refresh the summary
- summarise both Skomedal diagnostic runs
- add an exploratory k sensitivity of the Skomedal CUSUM-median chart
- add skomedal9069 results (pre-registered run, exploratory diagnostics, summary)
- summarise the Skomedal diagnostics, matched comparison and E13 identity check
- add exploratory Skomedal sensitivities (ticket rule, raw replay, hindsight season, matched h)
- add the Skomedal-style CUSUM baseline experiment on PVDAQ 9069
- add ratecontrol module (integral ticket-rate loop with any-window load bound)
- add Direction 4 rate-control experiment (integral ticket-rate loop on daily_z)
- add physical-confirmation feedback (whole-group drops) to evidence-merge runs
- add post-preregistration evidence-merge runs (fleet-peer baselines, partial combiner outages)
- replace pool cleaning by operator feedback in evidence merging
- add pool-cleaning variants to the evidence-merge exploration configs
- add pool cleaning to the evidence-merge channels
- add evidence-merge summary, group-openings log, real 9069 and 2107-design runs
- add evidence-merge exploration experiment (S, P1 with group faults)
- add evidence-merging detector (peer, group, seasonal channels, one budget)
- add e-detector gate table and EWR-vs-rate figure to the summariser
- add long-run variance inflation of e-detector bets and the inflated variants
- add e-detector masking scenarios on PVDAQ 9069
- add e-detector evaluation harness (S, P1) with normal-score betting
- add fleet-referenced conformal e-detector and its null Monte Carlo
- add post-hoc large-N check of the Direction 3 first-order prediction
- mark the first-order prediction in the Direction 3 figure
- add budget summary and capacity-split false tickets to Direction 3
- add Direction 3 energy-budget allocation experiment (S, P1, mechanism)
- add energy-weighted per-unit level allocation under a fleet budget
- add E16 summary, reproduction checks and decision rule
- add E16 scale-floor sensitivity experiment on PVDAQ 9069
- add the paper robustness table (post-fix E12b, E13, E15) and its source note
- add E12b results (E12 protocol rerun on the scale-floor fix)
- allow several commits when selecting E12 summary runs
- add the E12 vs E12b comparison summary
- add E12b pool diagnostics on the corrected scale floor
- select E12 summary runs by commit and output directory
- add E13 results (8 clean runs at 42b0b19 on the fixed library, summary, H1-H3 tables, figures)
- let the E13 summary select runs by commit for the pre-fix diagnostic
- add the E13 addition arm with E12's Jan-Feb 60-day history on 9069
- add E13 summary, H1-H3 tables and figures script
- add E13 full-year history experiment (9069 and 2107, both history arms)
- add E14 results (guarantee Monte Carlo, held-out pool diagnostics, masking, robustness table)
- add E14 summary, figure and robustness-table scripts
- add E14 guarantee diagnostics (Monte Carlo, held-out pool diagnostics, masking)
- add the E15 summary (Hypothesis A, spread, static share, cases, sanity) and figures
- add E15 ceiling baselines (quota, daily_z, cosmo_z), real-fleet mechanism and case-study runs
- add E12 held-out results (11 clean runs, summary, GC tables, figures)
- run E12 PVDAQ 9069 in seed halves to keep result.json under 500 kB
- report E12 recall by episode length
- count PVDAQ 9069 in the E12 GC1 and GC2 cells
- add PVDAQ 9069 as the primary held-out PV fleet of E12 and the E12 summary
- run E12 with the corrected conformal p-value and the restandardise ablation
- add PVDAQ (H2) and Hill of Towie (H4) fleets to E12
- add the E12 held-out evaluation (H1 synthetic, H3 CARE, D SolarEdge)
- add the Hill of Towie fleet loader with upgrade events
- add PVDAQ fleet loaders
- add a fleet-referenced conformal peer monitor
- add the E11 adherence and self-calibration summary, G1 table and figures
- add E11 M1 adherence and M3 self-calibrated experiments
- record E11 M2 power and M4 delta-sweep runs, summaries and figures
- add exclusion and centred-ablation sensitivities to the E11 G3 table
- add E11 power and delta-sweep summary with G2/G3 evaluation
- add E11 M2 matched-budget power and M4 delta-sweep experiments
- add a CARE peer-residual fleet adapter
- add fleet-calibrated peer-residual CUSUM and same-problem baselines
- add PV fault episodes and ticket-level metrics
- count E9 fleets where the fleet estimate wins per baseline
- add the E9 null-sensitivity run and its summary table
- add the E9 summary tables and figures script
- add E9 public-fleet experiment on SMD and CARE farm A
- summarise E10 standardisation variants and PV diagnostics
- add the E10 summary tables and figure script
- add E10 PV diagnostics per fault kind and per standardised feature
- add E10 robust standardisation experiments
- add E8 alarm-budget allocation, equal-load and suppression experiment
- add robust per-column standardisation for heterogeneous fleets
- add the E7 heterogeneity paired table and tidy its figure
- add the E7 summary tables and figures script
- add E7 heterogeneity and PV estimator-variant experiments
- add SMD and CARE to Compare fleet loaders with fetch scripts
- add E4 k-sensitivity run, summaries and figures
- read gzipped result.json in the E4 summary script
- add E6 operator-prior run, summaries and figure
- add E4 and E6 summary and figure scripts
- report the floor share in E4 and E6 estimation rows
- add E4 k-sensitivity and E6 operator-prior experiments
- add E3 detection run, summaries and figures
- add the E3 summary tables and figures; split PV via the fixed library seed
- record zhao2019 normal choice, causality and unit groups in E3
- add the E3 detection benchmark experiment
- add E1 estimation and E2 robustness experiments
- add E5 real PV fleet run, summaries and figures
- summarise E5 per string, story module and common-mode ablation
- add E5 real PV fleet case study experiment
- add a clean_share knob to synthetic fleets
- revise the fleet contamination estimator
- add baseline detectors for the fleet benchmark
- add estimation and detection metrics
- add synthetic fleets and PV fault injection

### Fix

- rolling-quantile validity requirement and stale daily_z default_cut in jam_core, with regression tests
- rolling-quantile matcher returns (alarms, tickets) in jam_eval
- use the first-opening hazard in the masking predictions of thm_ar_mc
- use column access for the mode column in the jreal summary
- skomedal baseline never alarms when no unit has enough history (jreal)
- score only tickets of monitored units in jreal (consistent episode set)
- run the jreal design grid serially (dynamic modules do not pickle)
- never charge a deep-priority opening in fleet_monitor
- parse single-episode fields in the mtrs summary
- name the mtrs standard-class columns unambiguously
- type-check clean mtrs driver
- satisfy ty in the multi-timescale experiment (cache key, period index)
- store the multi-timescale result table as a compact JSON string
- read calendar months in the stress injector in a way ty accepts
- run the mtrf synthetic fleet on 365 days with a 90-day history, as in D5
- clip the d5rs innovation scale update and cap protection at 14 days
- satisfy ty in the D5 river experiment code (no behaviour change)
- zero NaN lost energy of stress episodes on real fleets; add d5sb summariser
- label rate-EWR panels inside the axes
- type annotations in the Skomedal experiment scripts (no behaviour change)
- shorten the Skomedal by-year figure label
- load E15 daily_z inside the worker so the Skomedal run pickles
- load e15 baselines in the worker; add the skomedal9069 summary script
- type the groups argument of the Direction 4 helpers (ty)
- type the summariser's group keys
- close e-detector tickets with a capped log-evidence CUSUM; add summariser
- move the E13 adherence legend out of the panels and tint the budget band
- report the E15 conformal cross-check against pre-fix E12 counts as shares
- floor per-unit peer-residual scales at a share of the fleet median scale
- pooled recall and an outside legend in the E14 masking figure
- type-safe group keys in the E14 summary
- share the x label of the E12 EWR figure
- count the tested value once in the conformal peer p-value
- satisfy ty in the E11 adherence and self-calibration scripts
- tidy E11 power figure axes
- treat an undefined G2 ratio (matched EWR 0) as not passing in the E11 summary
- centre peer residuals on each unit's own baseline in the CUSUM detectors
- satisfy ty in the E7 experiment and summary scripts
- put CARE windows on one clock per farm before linking
- resume CARE chunks after Zenodo silently cuts a transfer
- satisfy ty in the E6 summary script
- stop E3 FAR error bars at the log-axis floor
- end experiment JSON files with a newline
- keep E1/E2 result files under the 500 kB commit cap
- leave room for the legend in the E5 story-module figure
- seed train_test_split for every seed, including 0
- exclude left-censored fault segments from alarm delays
- count each module once in evaluate_model
- pass an explicit random_state to detectors

### Refactor

- store CARE event evaluations as compact packed texts
- expose the continuous statistics of the Cambron and Papatheou charts
- make the mtrf experiment and summary type-check cleanly
- store d5rs monthly counts compactly to keep result.json under 500 kB
- compact D5 river results and split runs for the file limit
- aggregate e-detector Monte Carlo rows over seeds; final masking variants

## v0.2.1 (2026-10-20)

### Fix

- keep scale_df minmax working with duplicate column names
- **plot**: accept pandas Series in make_linspace

## v0.2.0 (2026-10-20)

### Feat

- add a pydantic-validated, git-traced experiment scaffold
- validate public API arguments with pydantic validate_call
- load SE_API_URL through pydantic-settings
- validate SolarEdge input data with pydantic on load

## v0.1.2 (2026-10-20)

### Fix

- test research-bib checker in tests/ and run it via uv

## v0.1.1 (2026-10-20)

### Fix

- explain a missing SE_API_URL instead of raising KeyError
- point get_yield FutureWarning at the user's call site
- correct type annotations so ty passes
- add timeout to SolarEdge API requests
- make matplotlib decision-boundary plot run on matplotlib 3.10
- use positional iloc in report_anomaly for pandas 3
- read SolarEdge API URL from SE_API_URL instead of hard-coding it
- support pandas 3 and current scipy

### Refactor

- move anomaly_panels smoke script out of tests/
- move package to src layout
- move timing benchmark to scripts/

## v0.1.0 (2024-02-22)

Baseline release, tagged retroactively on the last commit before the project adopted
Conventional Commits. History up to this tag used free-form messages (`UPDATE:`, `MINOR:`,
`REFACTOR:`, or plain sentences), which commitizen cannot parse, so it is summarised by hand.

### Feat

- Fleet-calibrated contamination tuning: global detector on pooled module data, per-module
  contamination estimate from the pooled score spread, local per-module detectors (2022-07)
- Previous time samples as features and an anomaly report printout (2022-08)
- SolarEdge module-level daily yield case study in `data/se_daily.json`

### Refactor

- Restructured package, plotting performance and documentation (2022-08)
- Moved source data to `data/`, linted, froze requirements (2023-10)

### Docs

- README introduction of the framework (2024-02)
