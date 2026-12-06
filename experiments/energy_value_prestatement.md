# Energy value of the headline lead (reviewer comment M12)

Written before the first run. EXPLORATORY: the three development wind farms were seen before.

**Question.** At the headline operating point (every method tuned alike to 2 notifications per turbine-year, mode `open2.0`; and at 2.2 exempt false alarms, mode `false2.2`), how much daily energy does the recall lead of PeerAID without on-delay (`ours_1d`) over the peer rule (`leloux_pub`), the duration rule (`rule_xy`) and the prediction rule (`papatheou_port`) cover?

**Definition (fixed here, not changed after the results).** The shortfall of a unit on a day is `(1 + b_roll) * m_G - E = -x * m_G`, with `x` the rolling-baseline peer deficit of `review_core.Sim` and `m_G` the peer-group median energy of that day. Days without a valid `x` (gated or missing) add zero. For a stop with onset `o` and end `e`, a method that opens in the credit window `[o, e + 2 d]` at first opening `t` leaves the shortfall summed over `(t, e]` unaddressed. A stop the method misses leaves the shortfall over `[o, e]` unaddressed. Reported per method: total shortfall of all stops, on found stops, on missed stops, unaddressed, each in MWh and per turbine-year; then the unaddressed energy of the competitor minus that of `ours_1d`, with a 95 % paired unit x calendar-month bootstrap interval (2000 draws, as the recall intervals).

**Settings.** Thresholds are re-matched by the code path of `review26_r1` (our cut, duration rule, peer rule) and `review28` (prediction rule, daily-energy port), same brackets, same match rule; a failed match leaves that farm out of the pooled rows.

**Expected reading.** `ours_1d` leaves less energy unaddressed than every competitor. The lead is larger in energy than in count if the missed stops are long, smaller if they are short. Money only if a published per-MWh value is cited in the repo.

**Verdict rule.** Supports a practical lead when the interval of the difference excludes 0. A difference whose interval includes 0 is reported as not distinguishable from 0.
