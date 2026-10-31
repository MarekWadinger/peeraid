# Pre-statement: analyses for the ninth fresh review (2026-10-30)

Written and committed **before** any run. Readings follow the rules here; nothing is re-tuned after seeing results.
Methods, matched cuts (per farm, at the duration rule's false-alarm count unless stated), the strict credit rule and
the paired bootstrap (turbines × months within farm, 2000 draws) are as in `research/results/FINAL_EXPERIMENT.md`,
`review3_analyses.md` and `review7_analyses.md`.

## F1 (wind): notice gained on stops both triggers find

- **Stops.** Labelled fault stops (development years, three farms, 24 h floor) that both our one-day outage alarm and
  the same alarm with a three-day trigger detect, each at its matched cut.
- **Measure.** Notice gained = the three-day alarm's first opening day minus the one-day alarm's, in calendar days,
  per stop. Report the median and mean with paired bootstrap intervals, pooled and per farm.
- **Energy-only reading** (descriptive, stated as a model). If a stop lasts until notification plus a response lag,
  the notice gained is the number of down-days saved per detected stop. Convert it to energy per turbine-year as:
  mean notice gained (days) × each farm's labelled stop rate (stops per turbine-year) × that farm's median daily
  energy per turbine on valid days. Report it per farm, as a model, not a measurement.
- **Reading.** "The one-day trigger gives earlier notice on stops both find" if the pooled mean notice gained is above
  0 with the 95 % interval excluding 0.

## F2 (withheld Hill of Towie 2025, post hoc): where the trigger loss lies

- Count deficit days on the 29 stops of 2025 as in M1 (valid days inside the stop with the deficit below the
  three-day variant's matched cut; use the development matched cut for Hill of Towie).
- Report the one-day and three-day recall per bin (0–1, 2, ≥3 deficit days) and the bin counts. Descriptive.

## F3 (wind): low-budget comparison with all three farms

- **Comparison.** Our outage alarm against our three-day peer reading at that reading's false-alarm count, including
  Hill of Towie at its widened-bracket match (outage cut 2.05). Pool all three farms, with the paired bootstrap.
- Also report the pooled comparison without Hill of Towie (the published table row) for reference. Descriptive.

## How results enter the paper

All three are reported whatever their direction.

- **F1.** If it holds, the paper states the energy-only benefit as notice days on stops both find, with the
  stated model. Otherwise the energy-only recommendation is removed.
- **F2.** It replaces the "we did not count deficit days for this year" sentence.
- **F3.** It replaces the pooled low-budget row, or adds the all-farm row beside it.
