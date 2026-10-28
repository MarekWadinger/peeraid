# Review analyses A-K: pre-statement (written and committed BEFORE any run)

Why: three reviewers attacked the journal draft. These analyses decide which claims survive. **All are post hoc and exploratory: every fleet and every year used here (Hill of Towie 2016-2024, Penmanshiel, Kelmarsh, PVDAQ 9069 and 7333, CARE farms A/B/C) was seen before. The withheld Hill of Towie 2025 year is read only through its stored run (`results/withheld_hot2025/...`); the sealed data are never loaded. No library code is changed; variants live in `experiments/review_*.py` and are labelled ablations. The method is frozen: option A (`research/results/option_b.md`, "Frozen settings").**

## Common settings (fixed here, for all analyses)

- **Final method = option A**: outage type on the rolling 90-day baseline (`outage_baseline="rolling"`), persistent type on the frozen baseline, window 90, d_big 0.5, d_small 0.05, n 7, groups "string", one-day on-delay, closes on the first valid day with x >= -d_big, no gate, `off_delay` 1.
- **Harness**: `types_wind` / `simple_bench` (v6 folds: history = first year, forward only; operator status-log labels; exempt-stop convention for false alarms; a fault is detected only by a NEW opening in [onset, end + 2 days]; GRACE 2). Fault-stop length = `(end - onset).days + 1`; bins 1, 2, 3-6, >= 7 days.
- **Matching** (as `split_baselines`): `types_core.match_count`, log bisection, 24 iterations, target = the competitor's exempt false-alarm count on that farm, bracket for the cut (0.06, 1.5) (analyses C and I: (0.06, 3.0)). A row is `ok` if the realised count is within [0.8, 1.25] x target (target 0: exactly 0). Rows that are not `ok` are reported with their counts and are left out of every pooled comparison and every conclusion (as in `split_baselines`: Leloux pooled = Penmanshiel + Kelmarsh).
- **Intervals**: paired unit x month two-way block bootstrap, 2000 draws, 95 % percentile (`anomalydetection.blockboot`, units and months resampled within a farm, seeds 0 and 1, as `v6_summarise`). Bin-wise recall and bin-wise differences use the same draws with the other episodes masked. No multiplicity correction (exploratory); counts are always printed next to a recall.
- **Competitors**: `rule_xy` (x 0.2: minor 0.8 / 7 days, major 0.6 / 3 days), `peers_leloux` (k 3, n 3), `v2021`, at published settings, same base harness. Competitor episodes come from the stored `v6_wind_*` runs for analysis A and are recomputed in the same code for the new variants.
- **No seeds** on wind (deterministic; the only randomness is the bootstrap, seeds fixed). PV (F): seeds 0-19, as `types_pv`.
- A run is reported only if `git_dirty` is false.

## A. Recall by fault-stop length (wind)

Source: stored runs only (`types_wind_split` for ours at published d_big 0.5 and at the matched points of `results/split_baselines/wind.csv`; `v6_wind_{hot,penmanshiel,kelmarsh}` for the competitors). Per bin and per farm and pooled: counts of faults, recall of ours (published and matched to each competitor) and of rule_xy, peers_leloux, v2021, difference with the bootstrap interval.
Reading: the claim "our advantage over rule_xy at equal false alarms is not confined to one- and two-day stops" is **supported** if the pooled difference in BOTH the 3-6 and the >= 7 bin is > 0 with the interval lower end > 0; **weakened** if either of them has an interval containing 0; **refuted** if either has an upper end < 0. The same wording for Leloux (matched farms only) and v2021. Bins with fewer than 10 faults are called inconclusive whatever the interval.

## B. On-delay ablation at matched false-alarm counts (wind)

Competitor variants (published thresholds, only the on-delay changes): `rule_xy_1d` = the rule_xy pair with the major rule at one day (q < 0.6 for 1 day; the minor 0.8 / 7 days rule kept); `rule_xy_major1d` = major rule only, 1 day; `leloux_pub` (n = 1, 3 sigma per-test rule of `jam_core.native`, the published per-test rule). Our variants (rolling baseline, d_small 0.05): `ours_1d` (the option A outage alarm) and `ours_3d` (opens on the 3rd consecutive valid day with x < -d_big; closes on the first valid day with x >= -d_big; baseline path unchanged). Pairs: ours_1d matched to each competitor variant's count; ours_3d matched to rule_xy, peers_leloux (both 3-day published) and v2021, and also to the 1-day competitor variants. Report per pair: counts, recall, difference with interval, recall by stop length.
Reading: the claim "the matched recall margin is not an artefact of the competitors' multi-day on-delay" is **supported** if ours_1d vs `rule_xy_1d` (pooled) and ours_3d vs the published rule_xy (pooled) both have difference > 0 and lower end > 0; **weakened** if either interval contains 0; **refuted** if either upper end < 0. For Leloux the same on the matched farms only (pooled Penmanshiel + Kelmarsh); a Hill of Towie match that is not `ok` is reported but not used. If `ours_3d` loses more than 0.10 pooled recall against `ours_1d` at the same target, I state that a 3-day on-delay is a costly change for our alarm.

## C. Combined (v6) rule re-matched with only the outage cut moved

Rule: `simple_rule` (outage and persistent in one state machine, frozen baseline), d_small fixed 0.05, n 7, window 90, d_big bisected to rule_xy's and peers_leloux's exempt false count (bracket (0.06, 3.0)). Reference rows: the stored v6 coupled match (D_big = 10 D_small, `v6_wind_*`) and the option A outage alarm matched to the same target. Reported: recall, difference to the competitor and to the option A outage alarm (paired intervals), and the share of labelled faults that start under an already-open combined alarm (the unit's alarm is on at the day before the onset), the same share for the coupled match and for the outage-only alarm.
Reading: "the old D_big = 10 D_small coupling explains the v6 matched loss" is **supported** if the re-matched combined recall is at least 0.05 above the stored coupled-matched recall (pooled) and its difference to the option A outage alarm has an interval containing 0; "masking explains" is **supported** if the re-matched combined recall stays more than 0.05 below the option A outage alarm AND the share starting under an open combined alarm exceeds the outage-only share by more than 0.05. Both or neither: inconclusive. Not `ok` matches are flagged.

## D. Trivial baseline

Alarm = one valid day with d < -t (d = unit / peer median - 1, low-energy gate as the library; no per-unit baseline), closes on the first valid day with d >= -t. t = 0.5 published; matched by bisecting t to each competitor's count (bracket (0.06, 1.5)). Report recall, counts, difference to ours matched to the same target (paired interval), recall by stop length.
Reading: "the per-unit baseline adds recall at equal false alarms" is **supported** if ours minus trivial (pooled, same target) has difference > 0 and lower end > 0; **not shown** if the interval contains 0; **refuted** if the upper end < 0.

## E. Workload facts (per farm; dev and withheld)

Dev (final method, published settings): openings per turbine-year (outage, persistent, both), raw and exempt false alarms per turbine-year for the outage type and for the persistent type (the persistent type is scored by the same harness for the first time on dev data in this run; its false alarms use the same exempt convention), precision, labelled fault episodes per turbine-year (`n_episodes / unit_years`), share of raw false outage openings removed by the exemption (1 - exempt / raw), outage openings per farm-week (farm monitored days / 7). Withheld year: the same quantities from the stored run `withheld_hot2025` (no re-run); P2 (matched ours minus rule_xy, same bootstrap and rule as `withheld_hot2025_summarise.py`) recomputed with the faults starting 2025-10-03 removed (the stored `scored_episodes` and the per-episode tables are in the same order; if they were not, I say it is impossible). Folding: I read the code and state where `fleet_wide_events` enters scoring.
Reading: descriptive. P2 after the removal counts as "unchanged" if the difference is > 0 with lower end > 0 as in the pre-registered rule; otherwise it is reported as changed, with the numbers.

## F. Unified PV credit rule

PVDAQ 9069 and 7333, seeds 0-19, the injectors and eligible units of `types_pv` / `v6_pv`. For outage (type outage), step (persistent) and ramp (persistent type, `ours_persistent`): recall of ours at published settings and matched to each competitor (the `types_pv_split` matching), and of rule_xy, peers_leloux, ali_peer_index, v2021, under (a) the existing rule (an alarm already open at the onset counts, `simple_inject._score` `detected`) and (b) the wind rule (a NEW opening in [onset, window end]; `new_opening` of the same function; window end as in `_score`). Per-seed recall, mean +- sd, ours minus competitor with a t interval over seeds.
Reading: "the PV recall advantage does not depend on crediting an alarm that was already open" is **supported** if, for outage and step, the (b) difference to rule_xy and peers_leloux has the t interval lower end > 0; **weakened** if it contains 0; **refuted** if the upper end < 0.

## G. Rolling-baseline blindness (no fix)

Option A outage alarm at published d_big on the wind farms. (1) For labelled stops >= 30 days (monitored period): per stop the share of its days (onset..end, within the data) under an open outage alarm, the median share, the pooled day share, the number of stops with share < 0.5, and the median number of days from onset until that alarm closes. (2) Recall of faults whose onset falls 1-45 days after the end of the previous labelled fault of the same turbine (previous = latest end before the onset, all labelled episodes of the turbine including the history year) against all other faults; difference with the unit x month interval.
Reading: **supports "the rolling baseline learns long stops away"** if the median per-stop share of days under alarm is < 0.5 AND (for 2) the recall after a recent fault is lower with an interval upper end < 0; **partial** if only one holds; **not shown** otherwise. Counts are printed.

## H. Hill of Towie against Leloux, option A

From the stored `types_wind_split` matched row for peers_leloux on Hill of Towie: target count, realised count and the cut. Then the extended bracket of I: the smallest count reachable at d_big up to 3.0. Reading: descriptive; the draft's "12 vs 30" is checked against these two numbers.

## I. Operating curve below 0.09 false alarms per turbine-year

Option A outage alarm on the three farms, d_big on a fixed grid: 25 log-spaced values from 0.06 to 3.0 plus 0.5 and 1.0 (counts, recall, false alarms per turbine-year exempt per farm and pooled). Plus per farm matching to Leloux's count with the extended bracket (0.06, 3.0), and ONE shared d_big whose pooled exempt false count is closest to Leloux's pooled count (Hill of Towie 12 + Penmanshiel 1 + Kelmarsh 0 as in the stored runs).
Reading: recall at Leloux's pooled rate (0.043 per turbine-year) is **measurable** if some grid or matched point has a pooled count within [0.8, 1.25] x 13; otherwise **not reachable** and I print the lowest pooled count reached and its recall.

## J. CARE with the final method

`care_native` harness unchanged (as `v6_care`: daily alarm to 10-minute steps with the one-day lag, a dataset on which the rule cannot run predicts "all normal", status counted). Alarm of the final method = outage (rolling) OR persistent (frozen) alarm of the unit, option A settings (`optA_union`); also the outage type alone (`optA_outage`). Score and interval exactly as `v6_summarise._care_rows` (event bootstrap, 1000 draws, `all95` and `scorable`), beside the stored combined-rule, v2021, Leloux, rule_xy and AE rows.
Reading: descriptive; "the final method is not worse than the combined rule" is supported if its `all95` score is within 0.03 of 0.542; AE (0.607 [0.568, 0.648]) is called comparable if the intervals overlap.

## K. Further published-setting competitors on wind (if time permits)

`papatheou_evs`, `cambron_ewma`, `skomedal_pub` at the published settings of `bench_core.methods()` (ports of the earlier benchmark), on the three farms; ours (option A outage) matched to each one's exempt false count; recall, counts, difference with the interval.
Reading: ours is **supported** against a competitor if the matched pooled difference > 0 with lower end > 0 on the farms where the match is `ok`.

## What would count as a failure of the draft

Any "weakened" or "refuted" above is reported in the note in those words, with the numbers, even if it contradicts the draft; no setting is changed after seeing a result, and a re-run for a bug is reported as such with the reason.
