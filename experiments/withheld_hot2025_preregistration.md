# Withheld validation on Hill of Towie 2025: pre-registration (written and committed BEFORE any 2025 data is downloaded)

> AI working note (`research/AI_USE.md`, not edited here). Not paper text. Written by Claude Code on 2026-10-25 on branch
> `exp/withheld-hot2025`. The author confirmed that option A (split baselines) is frozen. This file fixes the
> configuration, the competitors, the label rule, the history window, the scored period, the metrics, the statistics
> and the PASS / FAIL thresholds. **After this commit nothing in it may change.** Anything learned later goes into a
> dated addendum at the bottom, never into the sections above it. Order of events (the git history shows it):
> (1) harness commit `c03c574` (code only, no 2025 data on disk), (2) this file, (3) download of 2025 into a sealed
> directory, (4) one run, (5) result note.

## 1. The claim under test

One claim, stated before any 2025 number exists: **the frozen option A pipeline, calibrated only on seen data, keeps its
false outage alarms inside the grounded wind workload and beats the three competitors in outage recall at equal
false-alarm count on a year of one fleet that no earlier work has loaded.** "Beats" and "keeps" are the four tests
P1-P4 in section 7. Nothing else is claimed from this run; all other output is descriptive.

What "withheld" means here, and what it does not mean:

- The 2025 SCADA and alarm tables of Hill of Towie (record 22662930, v2.1.0) have never been downloaded, opened or scored
  by any session of this project (inventory: `research/results/validation_inventory.md`, which read only file names,
  sizes and zip directories).
- It is **a new period of a seen farm**, not a new farm: the same 21 turbines, the same loader, the same label rule.
  Option A itself was chosen on seen wind data (Hill of Towie 2016-2024, Penmanshiel, Kelmarsh) by a pre-stated rule
  (`split_baselines.md`), and option B's grid failed on the same seen data (`option_b.md`). So "calibrated only on seen
  data" is literally true and the new information is the new year, not a new site.

## 2. Frozen configuration (option A)

Library `src/anomalydetection/` at the commit below; the harness only builds the one-year fold and calls the unchanged
`types_wind` / `simple_bench` code that produced `results/types_wind_opta/20261025T150001Z-9e4e225`.

| Item | Frozen value | Where it is fixed |
| --- | --- | --- |
| Code commit (library + harness, source of the run) | `c03c574cf983029e85e20cb6382014fa164c9a6e` (library unchanged since `0e2285ca8557a79c3834ac5cb0d3739ec6646910`; the run must show `git_dirty: false` and `git diff c03c574 HEAD -- src experiments` empty) | git |
| Packages (as locked, `uv.lock` sha256 starts `7b3869ea37e645c3`) | numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, pyod 3.6.7, pydantic 2.14.1 | `uv.lock` |
| Alarm types in the claim | outage type only (P1-P4). The persistent type is run and reported as a secondary, descriptive row with no threshold | this file |
| Outage baseline | `outage_baseline="rolling"` (median of the unit's last 90 valid peer residuals; not frozen while alarmed) | `option_b_core.patched("optA")` |
| Persistent baseline | `persistent_baseline="frozen"` (the simple rule's protected baseline: frozen while the simple rule's own alarm is open) | same |
| `clip_quantile` | `None` (gate off) | config |
| `off_delay` | `1` (close on the first clear day) | config |
| Window `W` | 90 valid days; no alarm opens in the first 90 valid days of the history | library default |
| `D_big` (outage cut) | 0.5: opens on a valid day with `x = d - b < -0.5`, closes on the first valid day with `x >= -0.5` | `ALARM_TYPES.md` (a7eefb2) |
| `D_small` (persistent cut), `n` | 0.05 and 7 days: median of `x` over the last 7 valid days `< -0.05`, closes when `>= -0.025` | same |
| Peer groups, feature | `groups="string"` (the whole farm is one peer group), `feature="Values"` (daily energy) | library default |
| Peer residual | `d = unit / same-day peer median - 1`; low-energy gate on (`GATE_QUANTILE` 0.1 of the trailing `GATE_WINDOW` 30 days of the fleet median) | `peer.py` |
| Catch window | an opening counts for a labelled episode if it lies in [onset, end + 2 days] (`GRACE` 2) | `jam_core` |
| Matching procedure | our `D_big` is set by log bisection in the bracket [0.06, 1.5] (24 iterations; `D_small` stays 0.05) so that our exempt false-alarm count equals the competitor's; ties: closest count, then smaller count, then the smallest `D_big` (`types_core.match_count`); **matchable** = realised count within [0.8, 1.25] x target, or exactly 0 when the target is 0 (`bench_core.MATCH_OK`) | `types_wind._matched` |
| Seeds | none: the method is deterministic. The only randomness is the bootstrap (section 6) | |

The harness refuses any config other than this one (`withheld_hot2025.run` raises on a changed baseline, gate,
off-delay, window, `D_big`, `D_small` or `n`).

## 3. Competitors (published settings, same base detector family: peer residual from the same frame)

All three are run from the same history and monitored frames, with their stored-harness settings, not tuned:

| Competitor | Setting | Port deviation (ours) |
| --- | --- | --- |
| `rule_xy` (Severiano-type rule) | minor rule `q = y / peer median < 1 - x` for 7 consecutive valid days, major rule `q < 1 - 2x` for 3 days, `x = 0.2` (the paper's 0.80 / 0.60 pair); alarm = either | our reading (`peer.py`); the paper's physical reference is replaced by the peer median, the low-energy gate replaces its cloudy-day filter; the history is unused |
| `peers_leloux` (Leloux-type performance to peers) | per unit from the history: centre = median of `q`, `sigma_R` = RMS of the right half; daily condition `q < m - 3 sigma_R`; alarm after 3 consecutive valid days | our reading (`peer.py`); peers = the whole farm, not systems within 10 km |
| 2021 method, run forward | tag `method-2021` (`7a7a34041ed392da670294575cf6bf38f533d182`), pooled KNN over all units' (Values, Yields) days, per-unit contamination, local KNN per unit, `c0 = 0.0046`, seed 42, fitted on the 2024 history rows only and applied to 2025; missing days are 0 for the fit and carry no alarm | **not the 2021 protocol**: the 2021 evaluation split days at random and saw the future |

No other competitor is run (Ali is a PV method; conformal / Benjamini-Hochberg, EVT and Perini et al. are out of scope
for this run by the author's decision to use the three above).

## 4. Data, label rule, history window, scored period

- **Data**: Hill of Towie, 21 Siemens SWT-2.3-VS-82 turbines, Zenodo record 22662930 (v2.1.0, 2026-09-08), DOI
  10.5281/zenodo.22662930 (concept 10.5281/zenodo.14870021), CC BY 4.0, member `2025.zip` (1,596,220,683 B, md5
  `d3cd7edb535a45ffca1c7028b397f035` as listed by Zenodo). `2026.zip` (a wake-steering field test) is **excluded**.
  Fetched with `scripts/fetch_hill_of_towie.py --years 2025 --root data/external/heldout_hot_2025` into a sealed
  directory of the main checkout (gitignored), with `SOURCE.json` holding URL, DOI, licence, the md5 of the zip, the CRC of
  every member read, the sha256 of every written file and the fetch time. The fetch script keeps four tables
  (`tblSCTurGrid`, `tblSCTurbine`, `tblSCTurFlag`, `tblAlarmLog`), as for 2016-2024.
- **Allowed checks before the run** (integrity only): file sizes, the number of rows and months, the date range, the
  number of turbines, the sha256. **Not allowed**: any score, any episode count, any plot of power, any run of a detector.
  If a month or a table is missing, the run waits until the fetch is repaired; this is logged in an addendum.
- **Label rule**: `hill_of_towie_fault_labels` unchanged (`min_valid` 0.8): downtime runs where the turbine was ready for
  less than half of a 10-minute period, merged across <= 1 hour of readiness, longer than one day, kept only when the stop-cause
  timer `wtc_ScTurSto` ("fault") has the most seconds. Commanded, grid, environment and unavailable runs are not labels; they
  are the **exempt** stops (with 2 grace days either side, `jreal_core.hot_exempt`), so an opening inside one is not a
  false alarm in the exempt count. Loaded for years [2024, 2025] on one 10-minute grid, so runs crossing the year boundary stay
  one run. (Exempt stops are computed per data root, as in the earlier Hill of Towie folds, so a stop that crosses
  2024-12-31 is cut there; known, not corrected.)
- **History window**: 2024-01-01..2024-12-31 (seen data: it was in every earlier Hill of Towie fold). It is used only as
  history and baseline warm-up and **is never scored**: scored episodes and false alarms need an opening on or after 2025-01-01.
  Known feature of the history: nine turbines (eight from 2024-03-14, T21 from 2024-05-02, all to 2024-08-31) took part in the TuneUp pitch campaign,
  so their history includes a regime change; nothing is done about it.
- **Scored period**: 2025-01-01..2025-12-31. A **scored episode** is a labelled fault whose onset lies in that period, on a
  unit with at least 30 valid history days (`jam_core.context`). Faults that start in 2024 and continue into 2025 are not
  scored, but their days still make openings "inside a fault" rather than false.
- **Turbine-year** = observed unit-days on the monitored days / 365.25 (`jam_core.DAYS_PER_YEAR`), the unit-year of every
  earlier table (about 21 for a full year).

## 5. Metrics (all from the stored harness, `simple_bench._metrics`)

Primary (the four tests): (a) false outage alarms per turbine-year, exempt count (the measured metric, equal to
`false_rate_exempt`; it is the number behind the 3.3 cap in `option_b_prestatement.md` and the 3.49 of `split_baselines.md`); (b)
for each competitor, outage recall at that competitor's false-alarm count (section 2, matching) and the competitor's own recall.

Descriptive, reported with no threshold: false outage alarms per turbine-year, raw (any opening outside a labelled fault
window) and exempt; outage recall, precision (openings inside a labelled fault / all openings) and detection delay (median,
P90, days from onset) of ours at `D_big` 0.5 and at each matched point; every competitor's published-setting row; the
opening rate per turbine-year; the persistent type's openings, false rate, recall and precision (secondary; the wind
harness had no persistent measurement before); the matched `D_big` of every match; the share of scored unit-days missing.

## 6. Statistics

- Paired unit x calendar-month two-way block bootstrap (`blockboot`), **2000 draws**, units resampled over the 21
  turbines (stream seed 0) and months over the 12 months of 2025 (stream seed 1), as in `v6_summarise`; one fleet, so one
  stratum each. Statistic: pooled episode recall of ours-at-the-competitor's-count minus the competitor's recall, over the same scored
  episodes (paired). 95 % percentile interval; two-sided percentile p-value.
- **Holm** correction over the 3 competitors (family size 3). A competitor that is not matchable enters the family with p = 1.
  Holm-adjusted p is reported next to each interval. The PASS / FAIL decision below uses the **unadjusted** 95 % interval, as the
  author specified; if a Holm p of 0.05 or more accompanies a PASS, the result note says so in the same sentence.
- **Exploratory flag**: if fewer than **20** episodes are scored, the whole comparison is labelled exploratory in the verdict
  line, and the verdicts are still computed by the same rules.

## 7. PASS / FAIL thresholds (fixed now)

| Test | Rule | PASS means |
| --- | --- | --- |
| **P1** workload | `false_rate_exempt` of ours at `D_big` 0.5 **<= 3.3** false outage alarms per turbine-year | inside the Walgern onshore failure rate used as the grounded workload (`research/literature/10b_workload_wind_standards.md`; 3.3 failures per turbine-year, onshore, 1,089 turbines, 2006-2024) |
| **P2** versus `rule_xy` | matchable, recall(ours at rule_xy's count) **>** recall(rule_xy) and the 95 % interval's lower bound **> 0** | ours finds more at the same alarm count |
| **P3** versus Leloux | recall(ours at Leloux's count) is **not lower** than Leloux's by more than **0.10** (point estimate difference `>= -0.10`), **or** Leloux is **not matchable** (report which of the two applies) | no material loss against the very-low-alarm rule |
| **P4** versus the 2021 method | matchable, recall(ours at its count) **>** recall(2021) and the lower bound **> 0** | ours finds more at the same alarm count |

Rules for the corners: an unmatchable `rule_xy` or 2021 method is **FAIL** (nothing is shown). A competitor with 0 false
alarms (target 0) is matchable only if our count is also exactly 0. Ties and a lower bound of exactly 0 are FAIL. The
verdict function is `experiments/withheld_hot2025_summarise.py::verdicts`, tested in `tests/test_withheld_verdicts.py`
(corners above), and was written before any 2025 data existed.

## 8. Priors from seen data, and the power statement

**Priors (seen data, stated so nobody can say we were surprised):**

- P1 is **likely to FAIL**. Option A on seen Hill of Towie 2016-2024 raised 3.49 false outage alarms per turbine-year
  (577 exempt false openings, `split_baselines.md`), already above 3.3 there, and on the seen year 2024 alone the plumbing
  check gives 4.29 (`results/withheld_hot2025_dry/20261025T203340Z-c03c574`; 90 exempt false openings in 20.96 turbine-years). The 3.3 threshold was
  not moved to make it pass; option B, built to reach it, found no feasible grid point (`option_b.md`).
- P3: on seen data Leloux was **not matchable** on Hill of Towie (target 12, closest 30 in dev; target 0, closest 9 for 2024 in the check), so in 2025 it is
  likely to be not matchable, and P3 would pass by that clause, not by a recall comparison.
- P2 and P4 held on the seen year 2024 in the plumbing check (+0.652 [0.300, 0.926], +0.739 [0.429, 1.000]).

**Expected number of episodes**: 11 to 36 fault episodes per year, median 22 (seen Hill of Towie years 2017-2024, from
`real_labels.md`; the seen year 2024 has 23). 2025 is the same regime (AeroUp and TuneUp finished before 2025). If the number is
below 20 the comparison is exploratory.

**CI width this implies** (`experiments/withheld_hot2025_power.py`, `results/withheld_hot2025_power/summary.csv`, from the stored seen runs
`types_wind_opta/20261025T150001Z-9e4e225` and `v6_wind_hot/20261023T083531Z-1516806`; each seen year 2017-2024 is treated as a pseudo-withheld year, same bootstrap,
but the matching is the 8-year one, not redone per year, so this is indicative):

| Competitor | Episodes per seen year (min to max) | Median half-width of the 95 % interval | Seen years with lower bound > 0 |
| --- | --- | --- | --- |
| `rule_xy` | 11 to 36 | **0.39** (0.29 to 0.55) | **4 of 8** |
| 2021 method | 11 to 36 | **0.26** (0.00 to 0.40) | **8 of 8** |
| Leloux (not matchable over the 8 years; shown for the width only) | 11 to 36 | 0.32 | 0 of 8 (the difference is negative there) |

In words: with about 22 episodes the interval for a recall difference is about +-0.4 wide for `rule_xy` and +-0.26 for the 2021
method. Against `rule_xy` the test is **under-powered**: on seen data an effect of +0.2 to +0.8 gave a lower bound above 0 in only
half of the years, so P2 failing would not mean the effect is absent. P4 has enough power. P3 compares point estimates and
carries no power claim.

## 9. Run protocol

1. Commit this file (this commit), then fetch, then verify integrity (section 4).
2. `make experiment EXP=withheld_hot2025` **once**, from a clean worktree at a commit with `git diff c03c574 HEAD -- src experiments` empty. The result goes to
   `results/withheld_hot2025/<run_id>/` (`config.json`, `meta.json`, `result.json`; gzip if over 500 kB). Then
   `uv run python experiments/withheld_hot2025_summarise.py` writes `summary.csv` and `verdict.json` next to it.
3. **No re-run with a changed config, ever.** A re-run is allowed only if the first crashed before `result.json` was written (no number was seen), with the same config and code,
   and is logged in an addendum with the traceback.
4. Anything run or looked at after the verdict (other cut points, the persistent type, subsets, another history window, the 2026 months) is **post-hoc**, labelled so in
   the note, and not used for P1-P4.

## 10. What a FAIL means here (so it is not argued away later)

P1 FAIL = at the frozen thresholds the outage alarm exceeds the grounded workload on Hill of Towie, as the seen data predicted;
the result note reports it plainly and does not tune. P2 FAIL with a positive point estimate and a lower bound below 0 =
inconclusive for lack of episodes (section 8), reported as FAIL under the rule and described as under-powered, never as PASS.
