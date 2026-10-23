# Alarm duration: frozen (A) versus rolling (C) baseline, pre-statement (written and committed BEFORE any run)

Note: the brief said this file was already committed; it was not on feat/safeprocess-2027 or any branch, so it is written here from the brief, before running.

Question: does the rolling baseline (C, `baseline="rolling"`) let the alarm of a lasting fault close early, compared with the frozen baseline (A)?

Data: the injected persistent steps (5-30 %) of `types_pv`: PVDAQ 9069 and 7333, seeds 0-19, same injectors, eligible units, settings. No tuning, one run per variant.

Metric: for each step, the share of its days (valid days from onset to the end of the data) covered by an open alarm of the outage or persistent type (union). Pooled coverage = covered valid days over all valid days of all steps, per variant.
Also reported: median days from onset until the alarm closes while the fault is still on (the first alarm run from onset, outage and persistent merged; steps whose alarm never closes are counted as open to the end and listed separately).

Keep-C rule: C's pooled coverage is no more than 0.10 below A's. Otherwise keep A.
Exploratory: both fleets were seen before.
