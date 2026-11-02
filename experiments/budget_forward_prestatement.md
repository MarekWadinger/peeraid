# Pre-statement: does a false-alarm budget set on one year hold on the next? (2026-11-02)

Written and committed **before** any run. Exploratory: all three farms were seen in development. The withheld Hill of Towie
2025 year is **not** loaded or scored here (it was scored once and is never re-run); the reviewer's 2025 extension is left out
and said so in the note.

**Question.** The withheld-year test fixed the outage cut by design (0.5) against a 3.3 limit. It cannot say whether a limit
set in advance holds the budget. Does a cut chosen so that year y meets a stated budget also meet it in year y+1?

**Monitor.** The final outage alarm of the paper: one-day trigger (k = 1), rolling 90-day baseline, low-energy gate
(`review_core.Sim.episodes`, which reproduces `alarm_types.unit_alarm_episodes(outage_baseline="rolling")`). Harness, labels,
exemption (logged non-fault stops, 2 grace days), credit rule (new opening in [onset, end + 2 d]) and scoring as the A1 wind
folds (`experiments/review3_wind.py` folds, `jam_core` definitions). Only the outage cut theta varies, on a grid of **201 points,
log-spaced over [0.06, 1.5]** (the matching bracket). Calibration: grid cut whose count in year y is closest to the target,
ties to the more sensitive (smaller) cut.

**Years.** Calendar years of the monitored window (the first year of each fold is the history year): Hill of Towie 2017-2024,
Penmanshiel 2017-2023, Kelmarsh 2017-2024 (monitoring from 2017-05-01, so 2017 is partial). A year with under 0.5 observed
unit-years per turbine is dropped (not a calibration or test year). Rolling origin over every pair (y, y+1) with both kept.
Targets scale with each year's observed turbine-years.

**Targets.** (A) label-free: all openings per turbine-year, 2.0 (primary) and 4.0. (B) exempt false openings per
turbine-year, 3.3 (primary; the paper's onshore reference) and 1.0.

**Variants.** Calibrate on year y only (primary); on all kept years up to y (expanding, target scaled by pooled
turbine-years).

**Reference.** The stated fixed cut theta = 0.5, scored in every kept year: ratio of that year's count to each target.

**Measures**, per farm-year and pooled over farm-years: realised/target ratio in y+1; median, range, share within
[0.8, 1.25], share above 1.25; recall in y+1 (stops with onset in y+1, credit rule); and the Poisson expectation of the share
within the band for a perfectly calibrated count with the same mean (mean = target count in y+1; averaged over farm-years).
Openings cluster, so Poisson is the optimistic noise floor.

**Reading (fixed now, descriptive).** "A budget set on the previous year holds" for a target if at least two thirds of
farm-years land within [0.8, 1.25]; the general statement needs both primary targets (A at 2.0, B at 3.3, single-year
calibration). Otherwise we report that it does not. Direction (over/under) is reported whatever it is.
