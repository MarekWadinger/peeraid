# Pre-statement: spread of the short-stop share, and the notice model on acted-on stops (2026-11-01)

Written and committed **before** any run. Descriptive; nothing re-tuned. Stored A1 runs (`experiments/review3_wind.py`,
duration rule's count, published labels, 293 stops) and the H1 classes (`experiments/review11.py`) are reused.

## H9 (wind): how stable is the share of short-deficit stops?

- Per farm and per calendar year of stop onset (development years): number of stops, P_{≤2} = share of stops with at
  most two deficit days (three-day variant's matched cut, as in M1), and 1 d − 3 d recall with the paired bootstrap
  where a year has at least 10 stops (else the point value only). Hill of Towie 2025 (withheld, development cut 0.145)
  is added as the last row from the stored F2/A5 tallies.
- Report the range of P_{≤2} across years and the across-year standard deviation, per farm and over all farm-years
  with at least 10 stops.
- Reading (descriptive): the paper states the spread beside the pooled 58 % and in the contribution.

## H10 (wind): notice-gained model on stops with a logged operator action

- As F1 (`experiments/review9_prestatement.md`): mean notice gained on stops both triggers find, × labelled stops per
  turbine-year, × median daily energy per turbine; but counting only the 198 stops with a logged operator action (H1
  classes: site action or commanded time), both in the mean notice and in the stop rate.
- Report per farm and pooled the model energy per turbine-year and its ratio to the F1 figure.
- Reading (descriptive): the Discussion gives this restricted figure beside the F1 one and lists automatic resets as
  a factor that overstates the F1 figure.
