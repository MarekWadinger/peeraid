# Review 28 pre-statement: competitors on their native inputs (N1)

Written and committed before the first run. **Post hoc and exploratory** on the three development wind farms (Hill of
Towie 2016-2024 from `heldout_hot_2016/` and `hill_of_towie/`, Penmanshiel, Kelmarsh; 293 stops, 24 h floor), loaded as
`review26_r1` (same folds, harness, exemption, credit window, symmetric matching and bootstrap). The withheld Hill of
Towie 2025 year (`heldout_hot_2025/`) is not loaded. The library is unchanged; the native variants live in
`experiments/review28.py`.

Question source: every external report (ChatGPT A-F): the competitors are ported to daily energy and lose the inputs
their originals use, so their deficit may come from the port, not from the method.

## Native inputs

The farms' public 10-minute SCADA holds active power and nacelle wind speed for every turbine (generator temperatures are
not in the local data, so Cambron's EWMA, built for thermal faults, is dropped, as are Skomedal's surrogate and the 2021
method: none was built for this problem).

**Power curve.** Per turbine, from the history year only: 10-minute active power binned on the turbine's own wind speed
(0.5 m/s bins, periods with power > 0), median power per bin, linear interpolation, zero below the first and the
last bin's value above the last bin. Daily expected energy Ê = sum of the curve at each 10-minute wind speed / 6 over the
periods where power and wind speed are both present; daily energy E = sum of power / 6 over the same periods; a day needs
at least 80 % of its 144 periods, else NaN. The low-energy gate of our monitor (fleet median of Ê in the bottom 10 % of
its trailing 30 days) marks days invalid for every native method.

1. **Papatheou, native** (`papatheou_native`): the predicted output is the turbine's own power curve on its own wind
   speed (the paper's individual power curve), deficit = 1 - E / Ê; limit and decision as `competitors.papatheou_evs`
   (GEV by maximum likelihood on 7-day block maxima of the history deficit, level (1 - alpha)^7, alarm day when the
   deficit exceeds it). Published alpha = 0.01. Knob t = -log10(alpha), bracket [0.3, 8].
2. **Duration rule, native** (`rule_xy_native`): the paper's physical expectation is the power curve's Ê; q = E / Ê;
   alarm when q < 1 - x for 7 valid days or q < 1 - 2x for 3 valid days (`peer._condition`, `peer._hold`). Published
   x = 0.2 (ratios 0.80 / 0.60). Knob x, bracket [0.03, 1.0].
3. **Peer rule (Leloux), native** (`leloux_native`): reference = correlation-weighted mean of the other turbines' daily
   energy, weights = max(0, Pearson correlation of daily energy on the history), as the paper weights its neighbours;
   score s = E / reference; alarm day when s < median - k sigma of the history scores, one valid day. Published k = 3.
   Knob k, bracket [0.3, 8].

Every native method's alarm days become openings as `papatheou_evs` does (rising edges of the daily alarm frame,
`bench_core._alarm_out`).

## Comparisons

At the published setting, and with every method tuned per farm to 0.5, 1.0, 2.2 and 3.3 exempt false alarms and to 2
openings per turbine-year (symmetric design, `tc.match_count`, accept 0.8-1.25 of the target): pooled recall of each
native method, of its daily-energy port (`review26_r1` methods `leloux_pub`, `rule_xy`; `papatheou_evs` added here) and
of our one-day alarm; paired differences ours 1 d - native and native - port, 95 % paired two-way bootstrap intervals
(2000 draws).

**Reading (fixed now).** For each native method at 2.2 exempt false alarms per turbine-year: our alarm **leads** it
(interval of ours - native above 0), **ties** it (interval contains 0) or **trails** it (interval below 0). Reported as
found, whatever the direction, for every method and budget. "The port explains the competitor's deficit" if native - port
> 0 with the interval above 0 at 2.2.

## Not done

No change to our method, the labels, the folds or the exemption. The withheld year is not loaded.
