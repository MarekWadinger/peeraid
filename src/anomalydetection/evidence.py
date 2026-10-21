"""Evidence merging: peer, group and seasonal-history channels under one operator false-ticket budget.

Direction 2 (research/directions/evidence_merge.md). ``conformal_peer`` compares each unit with the fleet on the
same days, so it is blind when a whole peer group degrades together (the group median moves with it: the PVDAQ
9069 combiner 28.01 outage) and its daily slot cap masks simultaneous outages. This module adds channels and merges
them with one level alpha = B / (100 * DAYS_PER_MONTH):

- ``peer``: the ``conformal_peer`` p-value (unit statistic ranked in the trailing fleet pool), unchanged.
- ``group``: each peer group's median energy relative to the median of all group medians, centred and scaled by
  the group's own history, smoothed like the peer statistic and ranked among all groups' statistics over a trailing
  ``group_window`` days. Every unit of a group gets its group's p-value. A whole-group loss is one extreme group
  value, not n_G simultaneous unit values competing for alpha * |pool| slots.
- ``seasonal``: the unit's peer statistic ranked against the pool of all units' statistics on the same calendar
  window (+- ``season_halfwidth`` days) of earlier years (at least ``season_gap`` days back):
  p = (1 + #{pool <= T}) / (1 + |pool|). No self-masking: the pool does not contain the current fault.

Merging (weighted Bonferroni): alarm on unit-day (t, i) when p_k <= w_k(t) alpha for some channel k, with weights
summing to 1 over the channels defined on day t (``group`` needs >= 2 groups, ``seasonal`` needs an earlier year
in the data; definedness depends on the calendar and the fleet layout only, not on the data values). This is the
e-value merge ē = sum_k w_k e_k >= 1 / alpha of the threshold e-values e_k = 1{p_k <= w_k alpha} / (w_k alpha):
each E[e_k] <= 1 under its channel's null, the weighted mean is an e-value under ANY dependence (Vovk & Wang
2021), and Markov gives P(alarm) <= alpha. Calibrator e-values (e = kappa p^(kappa - 1)) are useless at operator
levels: alpha ~ 1e-3 needs e ~ 1e3, unreachable from p >= 1 / |pool|.
"""

import math
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, PositiveInt

from anomalydetection._validation import validated
from anomalydetection.peer import (
    DAYS_PER_MONTH,
    GATE_QUANTILE,
    GATE_WINDOW,
    Groups,
    _check_order,
    _frame,
    _peer_groups,
    _residuals,
    _robust_sigma,
)

type Channel = Literal["peer", "group", "seasonal"]
CHANNELS: tuple[Channel, ...] = ("peer", "group", "seasonal")


def _smooth(z: pd.DataFrame, smooth: int) -> pd.DataFrame:
    """Trailing ``smooth``-day mean, NaN days skipped (as ``conformal_peer``)."""
    return z.rolling(smooth, min_periods=max(1, smooth // 2)).mean()


def _pool_p(
    stat: np.ndarray, start: int, window: int, level: float | None = None, confirmed: np.ndarray | None = None
) -> np.ndarray:
    """Lower-tail conformal p-values of rows >= start against all columns of the trailing ``window`` rows (row t
    included, so the tested value is counted once): p = #{pool <= x} / |pool|. NaN where x or the pool is empty.

    Operator feedback (``confirmed``, bool like ``stat``, and ``level``): a value with p <= level (a ticket) on a
    confirmed cell (the inspection finds a fault) leaves the pool for later days, so a ticketed fault no longer
    masks the next one or itself. Null values are never confirmed, so the pool keeps every null value and the
    validity of p for a null value is unchanged (fewer fault values in the pool can only make it less conservative
    than before, never invalid).
    """
    ref = stat.copy()
    out = np.full((len(stat) - start, stat.shape[1]), np.nan)
    for t in range(start, len(stat)):
        x = stat[t]
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        pool = ref[max(0, t - window + 1) : t + 1].ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        p = np.searchsorted(pool, x[ok], side="right") / pool.size
        out[t - start, ok] = p
        if confirmed is not None and level is not None:
            cols = np.flatnonzero(ok)[(p <= level) & confirmed[t, ok]]
            ref[t, cols] = np.nan
    return out


def _seasonal_p(stat: pd.DataFrame, start: int, halfwidth: int, gap: int) -> np.ndarray:
    """p = (1 + #{pool <= x}) / (1 + |pool|), pool = all units' values on days d with t - d >= gap and calendar
    distance |doy(d) - doy(t)| <= halfwidth (circular). NaN where no such earlier day exists."""
    values = stat.to_numpy()
    index = pd.DatetimeIndex(stat.index)
    day = np.asarray((index - index[0]).days)
    doy = np.asarray(index.strftime("%j").astype(int))
    out = np.full((len(values) - start, values.shape[1]), np.nan)
    for t in range(start, len(values)):
        dist = np.abs(doy - doy[t])
        near = (np.minimum(dist, 365 - dist) <= halfwidth) & (day <= day[t] - gap)
        if not near.any():
            continue
        x = values[t]
        ok = ~np.isnan(x)
        pool = values[near].ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        if not ok.any() or not pool.size:
            continue
        out[t - start, ok] = (1 + np.searchsorted(pool, x[ok], side="right")) / (1 + pool.size)
    return out


def _group_stat(X: pd.DataFrame, n_hist: int, feature: str, groups: Groups, gate: bool, smooth: int) -> pd.DataFrame:
    """Smoothed group residual g = median_G y / median_G'(median_G' y) - 1, centred and scaled by the history."""
    y = X.xs(feature, level=0, axis=1).astype(float)
    gmed = y.T.groupby(_peer_groups(y.columns, groups)).median().T
    ref = gmed.median(axis=1)
    g = gmed.div(ref.where(ref > 0), axis=0) - 1
    if gate:
        fleet_median = y.median(axis=1)
        cut = fleet_median.rolling(GATE_WINDOW, min_periods=1).quantile(GATE_QUANTILE)
        g = g.mask(fleet_median < cut, axis=0)
    g_hist = g.iloc[:n_hist]
    g = g - g_hist.median()
    return _smooth(g / _robust_sigma(g.iloc[:n_hist]), smooth)


@validated
def resolution_window(alpha: PositiveFloat, n_streams: PositiveInt, min_window: PositiveInt = 30) -> int:
    """Trailing pool length (days) for which the smallest p-value 1 / (window * n_streams) is <= alpha / 2.

    Parameters
        ----------
        alpha:
            per-stream-day level of the channel.
        n_streams:
            values per day in the pool (units, or groups).
        min_window:
            lower bound on the window.

    Returns
        -------
        int window in days.
    """
    return max(min_window, math.ceil(2 / (alpha * n_streams)))


@validated
def channel_pvalues(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    window: PositiveInt = 30,
    group_window: PositiveInt | None = None,
    group_alpha: PositiveFloat = 1e-3,
    peer_alpha: PositiveFloat = 1e-3,
    confirmed: pd.DataFrame | None = None,
    smooth: PositiveInt = 7,
    season_halfwidth: Annotated[int, Field(ge=0, le=182)] = 15,
    season_gap: PositiveInt = 300,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> dict[str, pd.DataFrame]:
    """Return each channel's lower-tail p-value per monitored unit-day (module docstring), NaN = undefined.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames (``peer`` signature); per-unit and per-group centring and scale come from the history.
        window:
            trailing days of the peer pool (as ``conformal_peer``).
        group_window:
            trailing days of the group pool; None = ``resolution_window(group_alpha, number of groups, window)``.
        group_alpha, peer_alpha:
            the group and peer channels' levels; size the default ``group_window`` and set the ticket cut of the
            operator feedback.
        confirmed:
            operator feedback, bool time x unit over history + monitored days (missing = False): True where an
            inspection would find a fault. A ticketed (p <= level) confirmed value leaves the peer pool; a ticketed
            group value leaves the group pool when at least half of the group's units are confirmed that day.
        smooth:
            days in the trailing mean of the peer and group statistics.
        season_halfwidth, season_gap:
            calendar half-width and minimum lag (days) of the seasonal pool.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).

    Returns
        -------
        dict channel -> time x unit frame of p-values on the monitored days; "group" is all NaN with < 2 groups.
    """
    _check_order(X_history, X_monitor)
    n_hist = len(X_history)
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, True)
    r = r_hist if X_monitor is None else pd.concat([r_hist, r_mon])
    start = 0 if X_monitor is None else n_hist
    stat = _smooth(r / _robust_sigma(r_hist), smooth)
    conf = None if confirmed is None else confirmed.reindex(index=r.index, columns=r.columns).fillna(False).astype(bool)
    conf_np = None if conf is None else conf.to_numpy()
    out = {"peer": _frame(_pool_p(stat.to_numpy(), start, window, peer_alpha, conf_np), r_mon)}

    full = X_history if X_monitor is None else pd.concat([X_history, X_monitor])
    unit_group = _peer_groups(r.columns, groups)
    group_p = np.full(r_mon.shape, np.nan)
    if unit_group.nunique() >= 2:
        gstat = _group_stat(full, n_hist, feature, groups, low_energy_gate, smooth)
        gw = group_window or resolution_window(group_alpha, gstat.shape[1], window)
        gconf = None
        if conf is not None:
            gconf = (conf.T.groupby(unit_group).mean().T >= 0.5).reindex(columns=gstat.columns).to_numpy()
        gp_values = _pool_p(gstat.to_numpy(), start, gw, group_alpha, gconf)
        gp = pd.DataFrame(gp_values, index=r_mon.index, columns=gstat.columns)
        group_p = gp[unit_group.to_numpy()].to_numpy()
    out["group"] = _frame(group_p, r_mon)
    out["seasonal"] = _frame(_seasonal_p(stat, start, season_halfwidth, season_gap), r_mon)
    return out


@validated
def merge_alarms(
    pvalues: dict[str, pd.DataFrame],
    alpha: Annotated[float, Field(gt=0, le=1)],
    weights: dict[str, Annotated[float, Field(ge=0)]] | None = None,
) -> pd.DataFrame:
    """Weighted-Bonferroni merge: alarm where p_k <= w_k(t) alpha for some channel k.

    On each day the weights are renormalised over the channels that are defined that day for at least one unit
    (a channel undefined for the whole fleet that day gives its share to the others). Equivalent to the threshold
    e-value average (module docstring); valid under any dependence between channels.

    Parameters
        ----------
        pvalues:
            channel -> time x unit p-values (``channel_pvalues``), all on the same layout.
        alpha:
            merged per-unit-day level.
        weights:
            channel -> weight >= 0; None = equal weights over the channels in ``pvalues``.

    Returns
        -------
        pd.DataFrame, time x unit, bool alarms.
    """
    names = list(pvalues)
    if weights is None:
        weights = dict.fromkeys(names, 1.0)
    unknown = set(weights) - set(names)
    if unknown:
        raise ValueError(f"weights for channels without p-values: {sorted(unknown)}")
    like = pvalues[names[0]]
    w = np.array([weights.get(k, 0.0) for k in names])
    defined = np.stack([pvalues[k].notna().any(axis=1).to_numpy() for k in names], axis=1) & (w > 0)
    total = (defined * w).sum(axis=1, keepdims=True)
    share = np.divide(defined * w, total, out=np.zeros(defined.shape), where=total > 0)
    alarm = np.zeros(like.shape, dtype=bool)
    for j, k in enumerate(names):
        p = pvalues[k].to_numpy()
        alarm |= np.nan_to_num(p, nan=np.inf) <= (share[:, j] * alpha)[:, None]
    return _frame(alarm, like)


@validated
def evidence_merge(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: float | None = None,
    budget: PositiveFloat = 1.0,
    channels: tuple[Channel, ...] = CHANNELS,
    weights: dict[str, Annotated[float, Field(ge=0)]] | None = None,
    window: PositiveInt = 30,
    group_window: PositiveInt | None = None,
    smooth: PositiveInt = 7,
    season_halfwidth: Annotated[int, Field(ge=0, le=182)] = 15,
    season_gap: PositiveInt = 300,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    confirmed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merged peer / group / seasonal detector with one level alpha = budget / (100 * DAYS_PER_MONTH).

    Guarantee (research/directions/evidence_merge.md): if on unit-day (t, i) every defined channel's p-value is
    valid (P(p_k <= u) <= u under the null), the alarm probability is <= alpha whatever the dependence between
    channels, so a null unit's expected alarm days, hence false tickets, per 100 unit-months are <= ``budget``.
    The peer channel's validity needs ``window=1`` exactly (``conformal_peer``); the group channel's needs the
    groups' statistics in the pool to be exchangeable; the seasonal channel's needs this year's statistics to be
    exchangeable with the same calendar window of earlier years. With ``channels=("peer",)`` this is
    ``conformal_peer`` with the same budget.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames (``peer`` signature).
        threshold:
            -log10(alpha), overriding ``budget`` (for matched calibration).
        budget:
            false tickets per 100 unit-months.
        channels:
            channels to merge.
        weights:
            channel -> weight; None = equal over ``channels``.
        window, group_window, smooth, season_halfwidth, season_gap, groups, feature, low_energy_gate, confirmed:
            see ``channel_pvalues``; the default ``group_window`` and the feedback cuts use each channel's share of
            alpha with all channels defined (the smallest share it gets).

    Returns
        -------
        pd.DataFrame, time x unit, bool alarms on the monitored days.
    """
    alpha = budget / (100 * DAYS_PER_MONTH) if threshold is None else 10.0**-threshold
    w: dict[str, float] = {k: (1.0 if weights is None else weights.get(k, 0.0)) for k in channels}
    total = max(sum(w.values()), 1e-12)
    group_alpha = min(alpha * w.get("group", 0.0) / total, 1.0) or min(alpha, 1.0)
    peer_alpha = min(alpha * w.get("peer", 0.0) / total, 1.0) or min(alpha, 1.0)
    p = channel_pvalues(
        X_history, X_monitor, window=window, group_window=group_window, group_alpha=group_alpha,
        peer_alpha=peer_alpha, confirmed=confirmed, smooth=smooth,
        season_halfwidth=season_halfwidth, season_gap=season_gap, groups=groups, feature=feature,
        low_energy_gate=low_energy_gate,
    )  # fmt: skip
    return merge_alarms({k: p[k] for k in channels}, min(alpha, 1.0), w)
