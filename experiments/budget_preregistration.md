# Direction 3 (energy budget) pre-registration for the held-out run on P2

AI working note (`research/AI_USE.md`). Committed on 2026-10-21 **before** any run on P2. Do not change it after
seeing results. Context and the math are in `research/directions/energy_budget.md`.

## Disclosure

- Design data: S (`budget_syn_h0`, `budget_syn_h05`, `budget_syn_mech`) and P1 (`budget_9069`). They were run at commit
  `3bc7091`, then re-run at the commit of this file. The re-run adds the diagnostic `value_log_gain`; alarms and scores are unchanged.
- Before this file, P2 data were looked at only label-free:
  - the date range;
  - the spread of the inverters' typical production. The ratio to the fleet median is 0.67–1.04 over the first 60
    valid days and 0.75–1.15 over the first 120 days; KL(p ‖ u) = 0.007 for the history-median shares.
- No detector was run on 2017–2023. E12–E15 used only 2107's 2024–2025 data.

## Frozen design

Fleet P2:
- PVDAQ 2107, 24 inverters, `load_pvdaq_2107()` restricted to **2017-11-01 .. 2023-12-31**.
- E12 H2a protocol. Real events are masked by the fixed label-free rule (`_pvdaq_events`: zero_share 0.01,
  low_ratio 0.8, low_days 14).
- Then `inject_pv_episodes`, faulty share 0.04 (one inverter per seed).
- groups = "string" (one peer group), history = first 60 valid days, budgets B ∈ {2, 5, 10}.
- W = max(30, ceil(2 · 100 · 30.44 / (B · 24))) = 127 / 51 / 30 days.
- Seeds **0–49**. This deviates from the common seeds 0–9: with one episode per seed, 10 seeds would give 10
  episodes. Seeds 0–9 are reported separately as the common-protocol subset.

Capacities:
- "data": history-median production / fleet median;
- "drawn": nameplate κ_i = exp(0.5 Z_i), `default_rng(10_000 + seed)`, lost energy × κ_i, detectors on unscaled data.

Methods:
- `uniform`: conformal_peer at α (the current method);
- **`prop`** (primary allocation): w ∝ κ, water-filled into [0.5, 4], mean 1;
- `spjotvoll` (secondary): default design shift μ = Φ̄⁻¹(α);
- baselines `rule_xy` (x = 0.2) and E15 `daily_z` (k = −Φ⁻¹(α), n = 3).

Metrics as in `experiments/budget_alloc.py`.

## Predictions (from §3.3 of the note, written before the run)

Under constant elasticity, ΔEWR(prop − uniform) ≈ ε · KL(p ‖ u), where ε = dEWR / d log B of uniform.
- Expected ε ≈ 0.04–0.09 (S, P1).
- "drawn" (KL ≈ 0.12): ΔEWR ≈ +0.005 … +0.011.
- "data" (KL ≈ 0.007): ΔEWR ≈ +0.0003 … +0.0006.

With ~50 episodes these effects are below the resolution of the experiment, so we expect **not promising**.

## Decision rule

**Promising** iff, on the "drawn" capacities, both hold:
- the 95 % percentile bootstrap interval (10 000 resamples, default_rng(0)) of the mean seed-paired ΔEWR(prop −
  uniform) over seeds 0–49 lies entirely above 0 at ≥ 2 of the 3 budgets;
- prop's pooled false tickets per 100 unit-months ≤ 1.2 × uniform's at every budget.

Otherwise **not promising**. The "data" capacities are reported with the same rule. Spjøtvoll and the baselines
are reported, not decisive.

Consistency check (not a gate): does the interval contain ε̂ · KL̄? Here ε̂ is the least-squares slope of the
uniform mean EWR on log B in this run, and KL̄ is the mean over seeds of the realised KL of the capacity shares.
