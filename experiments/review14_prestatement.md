# Pre-statement: what the three-day arm's false alarms are (fourteenth review, 2026-11-01)

Written and committed **before** any run. Exploratory and descriptive; nothing in either arm is re-tuned.

## H8 (wind): attribution of the exempt false openings of both trigger arms

- **Why.** At the duration rule's count the three-day arm runs at a low matched cut (0.14–0.22 of the peer level),
  so part of its "false" openings may be real partial losses (derating, curtailment) that the stop labels do not
  credit; the comparison would then charge the three-day arm for losses it rightly found.
- **Openings.** The exempt false openings of our outage alarm with a one-day and with a three-day trigger, each at its
  A1 matched cut (`experiments/review3_wind.py`; rolling baseline, published gate), per farm.
- **Rule.** The rule-based attribution of `experiments/hot_false_outages.py` (`_classify` and the part decomposition,
  unchanged, its cuts as published there), applied to the opening day of each false opening: fault stop under one day,
  other stop not exempt, partial data, derating or curtailment, long stop unlabelled, baseline offset, icing, low wind,
  local wind deficit, unexplained.
- **Measures.** Per farm and pooled, for each arm: the count of exempt false openings and the share in each class.
  The **partial-loss share** = derating or curtailment + unexplained (a sustained partial deficit on a running unit
  that no stop, low wind, icing or data gap explains).
- **Reading** (descriptive). Report both arms' partial-loss shares. The paper adds a sentence that recall credits only
  full stops and states the three-day arm's partial-loss share whatever its size; if that share is above one half of
  the arm's exempt false openings, the paper also says that the trigger comparison is between alarms for stops, not
  between detectors of energy loss.
