"""Daily cross-sectional z detectors: ``daily_z``, the COSMO-style ``cosmo_z`` and the monthly ``quota``.

``cosmo_z`` is the COSMO port of the final benchmark (``jam_core`` reaches it through ``jreal_core``); ``daily_z`` is
one of the earlier designs in the earlier benchmark. Loaded by ``jpv_core``, ``jreal_core``, ``rate_loop``,
``rate_loop_variants`` and ``skomedal_port``. The code comes from the E15 baselines; its runs, configs,
pre-registration and summary were removed on 2026-11-03 and are in git history.

Every detector has the ``peer.py`` signature ``fn(X_history, X_monitor=None, threshold=None, **params)
-> alarms`` (bool frame, time x unit, on the monitored days; causal: the alarm at day t uses days <= t only) and
the pre-registered low-energy gate (``low_energy_gate=True``; a gated day is a NaN day on which the state holds).

- ``quota``: each calendar month, ticket the q = floor(B N / 100) units with the lowest mean of conformal_peer's
  step-1 statistic z = (r - m_i) / s_i (centred and scaled per unit with the history median and 1.4826 MAD) over
  the month so far. Decided daily on the month-to-date mean; a unit is ticketed at most once per month; a ticket is
  the single decision day (so the count per month is exactly q when at least q units have data). Literal reading
  ("pre-registered"): all q slots are open from the month's first day, so a greedy daily rule fills them on the
  first day with data. ``paced=True`` (sensitivity, NOT pre-registered): slot j of q opens on day ceil(j D / q) of
  the month (D = days in the month), so the q tickets are spread over the month and later slots see a longer
  month-to-date mean. The quota operates from the first day of the calendar month of the first monitored day: days
  of that month inside X_history count for the month-to-date mean and can spend slots (tickets there are not
  returned). This is continuous operation; it matters for a rolling origin set at an event onset (part C).
  ``threshold`` = q (a count; unlike peer.py, larger = MORE alarms). Equal-rate matching therefore searches the
  largest integer q whose ticket rate is <= the target (``match_quota``), the analogue of "smallest threshold".
- ``daily_z``: c = r - m_i (centred peer residual); daily cross-sectional robust z_t,i = (c_t,i - median_j c_t,j)
  / (1.4826 MAD_j c_t,j) over all units of the frame that day; alarm when z < -k on n = 3 consecutive valid days
  (``peer._hold``: NaN days hold the counter), k = -Phi^-1(alpha), alpha = B / (100 DAYS_PER_MONTH)
  (Epprecht / Hampel-type with duration). ``threshold`` = k.
- ``cosmo_z``: trailing 30-day mean of the daily robust z of ``daily_z`` (NaN days skipped, >= 15 valid days, the
  window may reach into the history), alarm when below -k = Phi^-1(alpha) (rognvaldsson2018selfmonitoring style,
  budget-derived alpha instead of 1e-5). Pre-registered (literal) reading: the mean itself is compared with
  Phi^-1(alpha). ``standardise=True`` (sensitivity, NOT pre-registered): compare sqrt(30) x mean, i.e. the cut is
  Phi^-1(alpha) / sqrt(30), COSMO's test of the window mean under independence. Only the label-free default
  differs; at equal rate the two are the same detector. ``threshold`` = k on the (unstandardised) mean.

``self_check()`` runs unit-test-like checks on toy fleets (quota meets its count exactly, causality of all three,
the n = 3 duration and NaN hold of daily_z, cosmo_z against a direct loop, the alpha -> k mapping, equal-rate
matching within target).
"""

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.episodes import DAYS_PER_MONTH, tickets_from_alarms
from anomalydetection.peer import (
    _condition,
    _hold,
    _residuals,
    _robust_sigma,
    _unit_thresholds,
    matched_threshold,
    ticket_rate,
)

type Groups = Literal["string", "fleet"]

COSMO_WINDOW = 30
"""Days in cosmo_z's trailing mean (pre-registered)."""
COSMO_MIN_PERIODS = 15
"""Valid days needed for cosmo_z's mean (half the window, as conformal_peer's smooth // 2)."""
DAILY_Z_DAYS = 3
"""daily_z's duration rule n (pre-registered)."""


def alpha_of(budget: float) -> float:
    """Per-day significance of a budget of ``budget`` false tickets per 100 unit-months."""
    return budget / (100 * DAYS_PER_MONTH)


def k_of(budget: float) -> float:
    """k = -Phi^-1(alpha(budget)) > 0 (daily_z, cosmo_z default cut)."""
    return float(-norm.ppf(alpha_of(budget)))


def quota_count(budget: float, n_units: int) -> int:
    """q = floor(B N / 100) tickets per calendar month (pre-registered)."""
    return math.floor(budget * n_units / 100 + 1e-9)


def _calendar(index: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: month key (12 year + month), day of month and days in that month (tz dropped)."""
    s = pd.to_datetime(pd.Series(index))
    if s.dt.tz is not None:
        s = s.dt.tz_localize(None)
    key = (s.dt.year * 12 + s.dt.month).to_numpy()
    return key, s.dt.day.to_numpy(), s.dt.days_in_month.to_numpy()


def _unit_z(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame | None, feature: str, groups: Groups, low_energy_gate: bool
) -> tuple[pd.DataFrame, int]:
    """conformal_peer's step 1 on history + monitored days: z = (r - m_i) / s_i; returns (z, rows of history)."""
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, True)
    r = r_hist if X_monitor is None else pd.concat([r_hist, r_mon])
    return r / _robust_sigma(r_hist), (0 if X_monitor is None else len(r_hist))


def _robust_daily_z(c: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional robust z of each day: (c - median) / (1.4826 MAD) across units (NaN if MAD = 0)."""
    med = c.median(axis=1)
    dev = c.sub(med, axis=0)
    mad = MAD_TO_SIGMA * dev.abs().median(axis=1)
    return dev.div(mad.where(mad > 0), axis=0)


def quota(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: float | None = None,
    budget: float = 1.0,
    paced: bool = False,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Monthly top-q quota on the month-to-date mean of z (module docstring). ``threshold`` = q (count)."""
    z, start = _unit_z(X_history, X_monitor, feature, groups, low_energy_gate)
    n_units = z.shape[1]
    q = quota_count(budget, n_units) if threshold is None else int(round(float(threshold)))
    month, dom, dim = _calendar(z.index)
    out = np.zeros(z.shape, dtype=bool)
    if q <= 0 or start >= len(z):
        return pd.DataFrame(out[start:], index=z.index[start:], columns=z.columns)
    values = z.to_numpy(dtype=float)
    current = None
    sums = counts = ticketed = None
    used = 0
    for t in np.flatnonzero(month >= month[start]):  # from the first day of the first monitored month
        if month[t] != current:
            current = month[t]
            sums, counts = np.zeros(n_units), np.zeros(n_units)
            ticketed = np.zeros(n_units, dtype=bool)
            used = 0
        assert sums is not None and counts is not None and ticketed is not None
        row = values[t]
        ok = ~np.isnan(row)
        sums[ok] += row[ok]
        counts[ok] += 1
        open_slots = math.floor(q * dom[t] / dim[t] + 1e-9) if paced else q
        free = min(open_slots, q) - used
        eligible = np.flatnonzero((counts > 0) & ~ticketed)
        if free <= 0 or not len(eligible):
            continue
        means = sums[eligible] / counts[eligible]
        pick = eligible[np.argsort(means, kind="stable")[:free]]
        out[t, pick] = True
        ticketed[pick] = True
        used += len(pick)
    return pd.DataFrame(out[start:], index=z.index[start:], columns=z.columns)


def daily_z(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: float | dict[str, float] | pd.Series | None = None,
    budget: float = 1.0,
    n: int = DAILY_Z_DAYS,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Daily cross-sectional robust z of the centred residual, alarm when z < -k on n consecutive valid days."""
    _, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, True)
    z = _robust_daily_z(r_mon)
    k = _unit_thresholds(k_of(budget) if threshold is None else threshold, z.columns)
    return _hold(_condition(z.lt(-k), z.notna()), n)


def cosmo_z(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: float | dict[str, float] | pd.Series | None = None,
    budget: float = 1.0,
    standardise: bool = False,
    window: int = COSMO_WINDOW,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Trailing ``window``-day mean of the daily robust z, alarm when below -k (module docstring)."""
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, True)
    r = r_hist if X_monitor is None else pd.concat([r_hist, r_mon])
    z = _robust_daily_z(r)
    stat = z.rolling(window, min_periods=COSMO_MIN_PERIODS).mean().where(z.notna())
    start = 0 if X_monitor is None else len(r_hist)
    stat = stat.iloc[start:]
    if threshold is None:
        k = np.full(stat.shape[1], k_of(budget) / (math.sqrt(window) if standardise else 1.0))
    else:
        k = _unit_thresholds(threshold, stat.columns)
    return _hold(_condition(stat.lt(-k), stat.notna()), 1)


NEW_METHODS: dict[str, Any] = {"quota": quota, "daily_z": daily_z, "cosmo_z": cosmo_z}
"""E15 baseline name -> detector (signature of peer.py)."""


def match_quota(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, target: float, **params: Any
) -> tuple[int, pd.DataFrame]:
    """Largest q in [0, N] with ticket_rate(quota(q)) <= target (binary search; rate is non-decreasing in q)."""
    n_units = X_history.xs(params.get("feature", "Values"), level=0, axis=1).shape[1]
    lo, hi = 0, n_units  # invariant: rate(lo) <= target (rate(0) = 0)
    cache: dict[int, pd.DataFrame] = {}

    def alarms(q: int) -> pd.DataFrame:
        if q not in cache:
            cache[q] = quota(X_history, X_monitor, threshold=q, **params)
        return cache[q]

    if ticket_rate(alarms(hi)) <= target:
        return hi, alarms(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ticket_rate(alarms(mid)) <= target:
            lo = mid
        else:
            hi = mid
    return lo, alarms(lo)


def match_threshold(
    method: Any, X_history: pd.DataFrame, X_monitor: pd.DataFrame, target: float, **params: Any
) -> float:
    """Label-free equal rate for a ``threshold``-knob detector: ``peer.matched_threshold`` on the monitored data."""
    return float(matched_threshold(method, X_history, X_monitor, budget=target, **params))


# ─── Self-checks ──────────────────────────────────────────────────────────────


def _toy(n_units: int = 50, start: str = "2021-01-01", n_days: int = 243, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n_days, freq="D")
    season = 1 + 0.4 * np.sin(np.arange(n_days) / 58)
    weather = 1 - 0.6 * rng.beta(0.6, 1.2, n_days)
    noise = 1 + 0.03 * rng.standard_normal((n_days, n_units))
    values = np.outer(season * weather, np.ones(n_units)) * noise
    cols = pd.MultiIndex.from_product([["Values"], [f"u.{i:02d}" for i in range(n_units)]])
    return pd.DataFrame(values, index=index, columns=cols)


def self_check() -> dict[str, bool]:
    """Unit-test-like checks of the three baselines; raises AssertionError on the first failure."""
    checks: dict[str, bool] = {}
    X = _toy()
    split = 59  # history = Jan 1 .. Feb 28 (59 days); monitoring from Mar 1
    H, M = X.iloc[:split], X.iloc[split:]
    p: dict[str, Any] = {"groups": "fleet", "feature": "Values"}

    # quota: exactly q single-day tickets on q distinct units in every calendar month, literal and paced
    for paced in (False, True):
        a = quota(H, M, budget=10.0, paced=paced, **p)
        q = quota_count(10.0, 50)
        assert q == 5
        months = _calendar(a.index)[0]
        tk = tickets_from_alarms(a)
        assert len(tk) == int(a.to_numpy().sum()), "quota tickets must be single days"
        per_month = a.groupby(months).sum()
        assert (per_month.sum(axis=1) == q).all(), f"quota count per month != {q}: {per_month.sum(axis=1).tolist()}"
        assert (per_month.to_numpy() <= 1).all(), "a unit ticketed twice in a month"
        checks[f"quota{'_paced' if paced else ''}_count_exact"] = True
    # quota with a mid-month start: slots spent on history days of that month count (continuous operation)
    a = quota(X.iloc[:70], X.iloc[70:], budget=10.0, **p)  # monitoring starts 2021-03-12
    assert int(a.loc[a.index < "2021-04-01"].to_numpy().sum()) == 0, "literal quota spends March on Mar 1 (history)"
    a = quota(X.iloc[:70], X.iloc[70:], budget=10.0, paced=True, **p)
    march = int(a.loc[a.index < "2021-04-01"].to_numpy().sum())
    assert march == 5 - math.floor(5 * 11 / 31), f"paced quota March remainder {march}"
    assert int(quota(H, M, threshold=0, **p).to_numpy().sum()) == 0
    assert int(quota(H, M, budget=1.9, **p).to_numpy().sum()) == 0  # floor(1.9 * 50 / 100) = 0
    checks["quota_month_carryover_and_zero"] = True

    # alpha -> k mapping
    assert abs(k_of(2.0) - float(-norm.ppf(2.0 / (100 * 365.25 / 12)))) < 1e-12
    assert 3.2 < k_of(2.0) < 3.3 and 2.9 < k_of(5.0) < 3.0 and 2.7 < k_of(10.0) < 2.8
    checks["alpha_to_k"] = True

    # daily_z: a unit at 0.5 x from day d0 alarms first on d0 + 2 (n = 3); a NaN day holds the counter
    Y = X.copy()
    d0 = split + 20
    Y.iloc[d0:, 7] *= 0.5
    a = daily_z(Y.iloc[:split], Y.iloc[split:], budget=2.0, low_energy_gate=False, **p)
    col = a.iloc[:, 7].to_numpy()
    assert not col[: d0 - split + 2].any() and col[d0 - split + 2], "daily_z n = 3 rule"
    Y.iloc[d0 + 1, 7] = np.nan
    a = daily_z(Y.iloc[:split], Y.iloc[split:], budget=2.0, low_energy_gate=False, **p)
    col = a.iloc[:, 7].to_numpy()
    assert not col[: d0 - split + 3].any() and col[d0 - split + 3], "daily_z NaN day must hold the counter"
    checks["daily_z_duration_and_hold"] = True

    # cosmo_z against a direct loop
    k = 1.0
    a = cosmo_z(Y.iloc[:split], Y.iloc[split:], threshold=k, low_energy_gate=False, **p)
    r = Y["Values"].div(Y["Values"].median(axis=1), axis=0) - 1
    r = r - r.iloc[:split].median()
    zz = _robust_daily_z(r).to_numpy()
    ref = np.zeros(a.shape, dtype=bool)
    state = np.zeros(zz.shape[1], dtype=bool)
    for t in range(split, len(zz)):
        for i in range(zz.shape[1]):
            w = zz[max(0, t - COSMO_WINDOW + 1) : t + 1, i]
            w = w[~np.isnan(w)]
            if not np.isnan(zz[t, i]) and len(w) >= COSMO_MIN_PERIODS:
                state[i] = w.mean() < -k
        ref[t - split] = state
    assert (a.to_numpy() == ref).all(), "cosmo_z differs from the direct loop"
    assert a.iloc[:, 7].any() and not a.drop(columns=a.columns[7]).to_numpy().any()
    checks["cosmo_z_direct_loop"] = True

    # causality: alarms on days <= t0 do not change when days after t0 change
    t0 = split + 40
    Z = X.copy()
    Z.iloc[t0 + 1 :, :10] *= 0.3
    for name, fn in NEW_METHODS.items():
        for kw in ({"budget": 10.0}, {"budget": 10.0, "paced": True}) if name == "quota" else ({"budget": 10.0},):
            a1 = fn(X.iloc[:split], X.iloc[split:], **kw, **p)
            a2 = fn(Z.iloc[:split], Z.iloc[split:], **kw, **p)
            assert a1.iloc[: t0 - split + 1].equals(a2.iloc[: t0 - split + 1]), f"{name} {kw} is not causal"
            checks[f"{name}{'_paced' if kw.get('paced') else ''}_causal"] = True

    # equal-rate matching stays within its target
    target = 3.0
    q, aq = match_quota(H, M, target, **p)
    assert ticket_rate(aq) <= target and ticket_rate(quota(H, M, threshold=q + 1, **p)) > target
    thr = match_threshold(daily_z, H, M, target, **p)
    assert ticket_rate(daily_z(H, M, threshold=thr, **p)) <= target
    checks["equal_rate_within_target"] = True
    return checks


if __name__ == "__main__":
    print(self_check())
