# Pre-statement: the last reviewer analyses (2026-10-31)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Methods, competitor ports, matching (per farm, at the duration rule's false-alarm count unless stated), the strict
credit rule, deficit days and the paired bootstrap (turbines × months within farm, 2000 draws, cuts fixed at their
full-sample match) are as in `research/results/review3_analyses.md` (A1, `experiments/review3_wind.py`),
`review7_analyses.md` (M1/D2) and `review9_analyses.md` (F1, F3). Development years, published labels, 293 stops.

## H1 (wind): how did the labelled stops end?

- **Why.** The recall gap counts stops the farm's control system or staff ended anyway; the paper's claim is scoped to
  stops that end without the monitoring party acting. How many of the 293 stops show a logged operator action is an
  open question (opponent).
- **Penmanshiel and Kelmarsh** (operator status log). For each labelled stop, look at the turbine's status rows that
  start between the stop's first second and 1 h after its last second:
  - **site action:** a row with Message containing "on site" or "without login", or Service contract category
    "Manual stop (service)";
  - else **remote action:** a row with Message "Manual stop - remote" or Service contract category "Remote stop";
  - else **no logged action** (automatic reset, an unlogged remote reset, or an unlogged visit; the log cannot tell).
- **Hill of Towie** (no operator event log; the alarm-code list has no service codes). Proxy, stated as such: **commanded
  time** = the commanded stop-cause timer (`wtc_ScComSto_timeon`) is non-zero in any 10-min period from the run's first
  period to 1 h after its last; else **no logged action**.
- **Measures**, per farm and pooled:
  - counts and shares of the classes;
  - the classes against deficit days (0–1, 2, ≥ 3; three-day variant's matched cut) and against stop length
    (≤ 3 days, > 3 days);
  - recall of 1 d and 3 d (each at its matched cut) and 1 d − 3 d with the paired bootstrap, within "any logged
    action" (site + remote + commanded time) and within "no logged action".
- **Reading** (descriptive). "The trigger gap also holds on stops with a logged operator action" if the pooled
  1 d − 3 d within "any logged action" is above 0 with the 95 % interval excluding 0. Report the size in both groups
  whatever the result.

## H2 (wind): notice gained at the label-free match

- As F1, but with both alarms at the match on all openings (the paper's label-free match: our cut set so that the
  one-day alarm's total openings match the three-day variant's, per farm).
- Report the number of stops both find, the median and mean notice gained (calendar days), pooled and per farm, with
  paired bootstrap intervals. Stored runs if they hold the per-stop first-opening days; else re-run with the same code.
- **Reading.** "The notice gain does not depend on the match" if the pooled mean is above 0 with the interval excluding
  0.

## H3 (wind): per-farm one-day against three-day at low budgets

- At 0.5 and 1.0 false alarms per turbine-year: per farm, set each alarm's cut to that false-alarm count (bisection to
  0.8–1.25 times the target, as elsewhere; widen the bracket only as in F3 and report it), then 1 d − 3 d recall with
  the paired bootstrap per farm and pooled.
- **Reading** (descriptive). Report every farm's difference and interval; state where an interval excludes 0 in
  either direction.

## How results enter the paper

All three are reported whatever their direction, each as one or two sentences in the Results or Discussion and a table
in the supplement.

- **H1.** The Discussion paragraph "Whose stops the recall gap describes" states the shares. If the gap does not hold
  on stops with a logged operator action, the abstract, Contributions and Conclusion scope the recall gap to stops
  without one.
- **H2.** One sentence next to the notice-gained result.
- **H3.** Replaces "the matched evidence ends" sentence on the low-budget range, or adds the per-farm intervals to it.
