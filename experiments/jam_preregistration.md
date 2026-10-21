# jam pre-registration: adaptive model + fixed rule, held-out evaluation (bar v4)

AI working note (`research/AI_USE.md`). Binding for the held-out runs `jam_7333`, `jam_penmanshiel`, `jam_kelmarsh`,
`jam_9068` and `jam_mask`. Committed BEFORE any held-out fleet was loaded for scoring (the loaders were run only on the
design fleets and on a design-fold smoke test). Bar: `research/JOURNAL_DECISION_CONTROLLER.md` v4 (commit 3a856ae), not
moved. The code of `jfar_*` in earlier plans is the same code under the prefix `jam_` (renamed: prefix `jam`, note
`research/results/jam.md`).

## Environment (recorded)

- Python 3.12.11 side venv (not the project `.venv`): `anomalydetection` installed editable from this worktree, PyPI
  `river==0.22.0`, `safeband` by a `.pth` path entry to `../adaptive-interpretable-ad`
  at commit `018038ac5023df16a34a40f7271427b1d125c0bd` (clean; read-only; stored per Result in `provenance`). The Python
  3.14 bump is blocked (safeband and reshift lack packaging). reshift: not run.
- `uv.lock` sha256 `7b3869ea37e645c3ddfd3202f5e5c02ddde2095a62a9334613e9530ef2b73f85`; `uv pip freeze` of the side venv sha256
  `ec4b3aa8cdeaf5da249e8b10ba8ae3054bb95102f7a65c9cabe708e3bcae6095` (pandas 2.3.3, numpy 2.5.4, scipy 1.18.1, river 0.22.0).
- Code commit at registration: the HEAD printed in `git log` after this file's commit; the experiment code is commit
  `dd8ab39` and earlier (`experiments/jam_core.py`, `jam_engine.py`, `jam_eval.py`, `jam_mask.py`, `jam_summarise.py`).
- Design run `results/jam_design/20261021T170711Z-a1ce313` was started on a clean tree at `a1ce313`; while it ran,
  `jam_core.py` was edited additively (rolling-quantile and held-out loaders, lint) and the workers reload it per task,
  so late tasks used the later file. No function used by the design grid changed. The rolling-quantile design run is
  `results/jam_design_rq/20261021T174855Z-dd8ab39`.

## Problem and units

Target epsilon false alarms per unit-year, epsilon in {0.1, 0.25, 0.5, 1.0}. r_star = epsilon / 365.25 openings per
unit-day; the controller baselines take B = 100 epsilon / 12 tickets per 100 unit-months (r_star = B / (100 days-per-month)).

## Method (frozen)

Per unit the adaptive model of the centred peer residual r (`peer._residuals`, string groups, low-energy gate) gives the
one-step innovation e; z = e, or its day's cross-sectional robust z (`xs`). p = Phi(z), lower tail. FIXED rule: alarm
opens after n consecutive valid days with p < alpha, closes after m consecutive valid days with p >= alpha.

alpha(epsilon, n, m) (label-free, never tuned): under i.i.d. uniform p the opening rate per valid day is
lambda(alpha) = 1 / (T_n + W_m), T_n = (1 - alpha^n) / ((1 - alpha) alpha^n), W_m = (1 - q^m) / ((1 - q) q^m),
q = 1 - alpha (renewal argument, `jam_engine.alpha_of`); alpha solves lambda(alpha) = epsilon / 365.25 on the increasing
branch. For (n, m) = (5, 7): alpha = `alpha_of` of each epsilon (stored per row). Tests: `tests/test_jam_core.py` (inverse,
simulation within 10 %).

Models (walk-forward tuned on design data only; engines verified equal to the packages): `sb` = safeband
`GaussianScorer(Rolling(Gaussian, t_e))` (q 0.99735, grace 20, t_a = t_e / 4), `fast` = `fleetmon._innovations`
(rolling median + clipped AR(1)). Grid: family x t_e in {30, 60, 120} x freeze {no, yes: skip the unit's update while its
alarm is open} x xs {no, yes} x n in {2, 3, 5, 7} x m in {3, 7} (freeze: n in {3, 5}; fast freeze t_e in {30, 60}).

Selection (`jam_summarise.py design`): design cells = (design fleet, epsilon), folds pooled per fleet; a cell is
informative if epsilon x unit-years >= 5. Validity = share of informative cells with the event-level false rate (exempt
adjusted where provided) in [0.5, 1.2] x epsilon; candidates = configs within 0.05 of the best validity; then the best
mean fold recall (over folds with episodes); ties (<= 0.005) to the lower complexity.

**Frozen configurations (design result, 29 informative cells):**

| Role | Config | Design validity | Mean fold recall |
| --- | --- | --- | --- |
| adaptive, family fast (primary: higher validity) | t_e 30, freeze, xs, n 5, m 7 | 10 / 29 = 0.34 | 0.283 |
| adaptive, family sb | t_e 60, freeze, xs, n 5, m 7 | 4 / 29 = 0.14 | 0.338 |
| ticket_controller (best v3 design config, daily_z) | block, gain 1, k_min 1, k_max 5, n 2, off 7 | 0.83 on its v3 criterion (reachable cells; max 0.86) | 0.267 |
| rolling quantile window | 30 | 3 / 29 | 0.020 (windows 90 / 365: validity 0.03, recall 0.33) |

Exact keys (as in the TOMLs): `fast|W30|fz1|xs1|n5|m7`, `sb|W60|fz1|xs1|n5|m7`, `block|g1|kmin1|kmax5|n2|od7`.

The design shows that the formula alpha does NOT give in-band false rates on most design cells (the best validity is 0.34).
This is recorded before the held-out run; the held-out claim is not rescued by retuning alpha.

## Baselines (same residual / statistic, one ticket logic)

- Native static calibrations at published settings: Leloux 2014 (`leloux` statistic, k = 3, and Gaussian cut at epsilon,
  n = 1, off 1), Skomedal 2021 (`skomedal_baseline`: 10-year rule "pub" and budget replay at epsilon "eps"), COSMO /
  Rögnvaldsson 2018 (`cosmo_z`, alpha = r_star, literal and sqrt(30)-standardised), Farouq 2022 (`farouq_conformal`, new, own
  past window 730 d and expanding, per-test level r_star, eqs. (8.4), (8.11)-(8.12) of the thesis chapter), safeband alone
  (q = 0.99735 and q = 1 - r_star, deficit side, n = 1), rolling empirical quantile RQ-30 (Abdulwahab 2026 RQ-W, one-sided; the
  frozen adaptive rule n, m with the formula alpha; the adaptive-limit method that fixes the LEVEL in advance).
  Adaptive-limit methods are native baselines that fix the level in advance.
- Alarm-count controllers on `daily_z`: `ticket_controller` (frozen config), ACI, conformal PID, Shin 2020,
  Martinez Gil 2026, Bridges 2017 (defaults; ticket logic n, off of the frozen controller config).
- Extra rows: stack = `ticket_controller` on the adaptive model's cross-sectional innovations.
- Not run: Luo 2023 (CEP 137:105534, closed access, no repository copy, method is a multilayer Bayesian network with transfer
  entropy for multivariate process alarms, not implementable from the abstract); Abdulwahab 2026 v41 DDR (needs its
  Equation (3) with the dependence and drift estimates tuned to hourly packet streams; only its rolling quantile RQ-W is
  implemented); reshift.
- Precedent for matched-rate evaluation: Heydari 2026 (`Heydari2026AlarmBudgetedICS`), detectors compared at a matched
  alarm-event rate.

## Held-out fleets and metrics

7333 (history = first year; 112 units; labelled outages), Penmanshiel (to 2023-12-31; history = first year), Kelmarsh
(burn-in Jan-Apr 2016 dropped; history = the next year; 6 units), 9068 (secondary, common-cause). Strict causal forward
pass; units with < 30 valid history days not monitored. Event-level false-alarm rate per unit-year = openings outside
[onset, end + 2 d] of labelled episodes of the unit; for Penmanshiel / Kelmarsh also outside exempt unlabelled stops (any
Stop of the status log with an end, runs >= 24 h merged across 1 h, every IEC category, +- 2 d); none for 7333 / 9068, so
their rates are upper bounds. Also: day-level FAR, MAR, average alarm delay (Xu), episode precision / recall / F1,
median and P90 time to detect, cumulative false openings by month (vs epsilon x t), secondary (ours) total rate, EWR.

## Tests (exactly as in the bar)

- **G1.** Cells = held-out fleet x epsilon (primary fleets 7333, Penmanshiel, Kelmarsh; 9068 reported with and without).
  Pass if the event-level false rate of the primary adaptive detector is in [0.5, 1.2] x epsilon in >= 80 % of cells
  (unresolvable cells reported separately: alpha_of unresolvable, or epsilon x unit-years < 5 expected false alarms);
  share in band and median |log((n_false + 0.5) / (epsilon x unit-years))| strictly better than every static native
  baseline (incl. RQ-30) and not worse than the best alarm-count controller.
- **G2.** Per fleet at epsilon = 0.5 (primary; all epsilon reported): every baseline's knob (Leloux cut, COSMO cut, Farouq
  level, Skomedal h multiplier, safeband quantile, RQ level; controllers: their budget) is bisected, label-free, to the
  smallest total opening count >= the adaptive detector's (conservative for the baseline; `reached` flag if it cannot).
  Paired bootstrap (2000, resampling units) of recall(adaptive) - recall(baseline); best baseline = highest matched recall
  on that fleet and epsilon. Non-inferior if the lower 95 % bound > -0.03; significantly worse if the upper bound < 0. Pass
  if non-inferior on >= 2 of 7333 / Penmanshiel / Kelmarsh and significantly worse on none.
- **G3.** Persistent faults injected per seed 0-19 into 7333 (`inject_stress_episodes`: 8 ramps 90-365 d and 8 steps
  60-365 d, depth 5-30 %, no seasonal units), epsilon = 0.5. Pass if the share of persistent-fault labelled days under an open
  alarm >= 0.8 (mean over seeds; also reported for days with loss >= 5 %) and ramp + long recall >= the best static
  baseline's at matched rate (paired by seed, mean difference with a t interval).
- **G6.** >= 1 fresh PV and >= 1 fresh wind fleet with >= 30 scored episodes, the small fleet reported, >= 2 adaptive families (`sb`, `fast`).
- G4, G5: not part of this evaluation.

## Power note

Penmanshiel has about 110 episodes (paired recall SE about 0.03-0.05), 7333 160 episodes in 65 units, Kelmarsh about 29 in 6
units: the +-0.03 margin cannot be shown non-inferior on Kelmarsh unless the recalls coincide (interval half-width >= 0.08),
so G2 can only pass through 7333 and Penmanshiel. At epsilon = 0.1 a fleet of 6 units over 7 years expects 4 false alarms: the
band [0.5, 1.2] epsilon is then decided by Poisson noise (reported with exact intervals via the per-unit counts).
