"""Peer-residual detectors of persistent underperformance and their false-ticket calibration (SPEC3, problem P).

Every detector has the signature ``fn(X_history, X_monitor=None, threshold=None, **params) -> alarms``:

- ``X_history`` and ``X_monitor`` are fleet frames, index = time (sorted), columns = MultiIndex (feature, unit);
  the monitored days must come after the history. With ``X_monitor=None`` the detector runs on the history itself.
- ``alarms`` is a bool frame, time x unit, on the monitored index. It is causal: the alarm at day t uses the history
  and monitored days <= t only (sequential statistics, trailing windows; per-unit parameters come from the history).
- ``threshold`` is one knob, monotone (larger = fewer alarms), a scalar or a per-unit mapping/Series. ``None`` = the
  method's own label-free default (its published value; for ``fleet_cusum`` the fleet calibration below).

A ticket is a maximal run of consecutive alarm days of one unit (``tickets_from_alarms`` in ``episodes`` builds the
ticket list; ``ticket_rate`` here only counts). Rates are tickets per 100 unit-months, a month = 365.25 / 12 days.

Shared inputs. The peer residual (``peer_residuals``) r_t,i = y_t,i / median_{j in G(i)} y_t,j - 1 cancels weather,
season and fleet-wide events. The pre-registered low-energy gate (``low_energy_gate=True``, all detectors) sets r to
NaN on days whose fleet-median energy is in the bottom 10 % of the trailing 30 days (causal, and seasonally adaptive:
an expanding quantile would gate most winter days after a summer start); on a NaN day every detector holds its
state (CUSUM sums and on-delay counters do not move, the alarm state of the previous day is kept).

``calibrate_threshold`` is the contribution: it sets any registered detector's threshold for a false-ticket budget B
from contaminated history, with the alternatives the experiment compares (``trim`` = "fleet" | "none" | "oracle" |
"nominal_arl0" | "own_history"). It only ever sees ``X_history``: pass a burn-in or an expanding window, never the
monitored days, to keep the headline mode causal.
"""

import hashlib
import inspect
from collections.abc import Callable
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from anomalydetection._validation import Fraction, NonNegative, validated
from anomalydetection.baselines import _pyod_layout
from anomalydetection.core.model import MAD_TO_SIGMA, MAX_CONTAMINATION, MIN_CONTAMINATION, estimate_outliers_rate
from anomalydetection.core.model import fit_model as _fit_model
from anomalydetection.episodes import tickets_from_alarms

DAYS_PER_MONTH = 365.25 / 12
"""Length of the month in "tickets per 100 unit-months"."""

GATE_QUANTILE = 0.1
"""Pre-registered low-energy gate: days below this quantile of the trailing fleet-median energy are skipped."""

GATE_WINDOW = 30
"""Trailing window (days, the gated day included) of the low-energy gate's quantile."""

SIEGMUND_SHIFT = 1.166
"""Siegmund's boundary correction for the normal CUSUM, ARL0 ~ (exp(2 k b) - 2 k b - 1) / (2 k^2), b = h + 1.166."""

type Groups = dict[str, str] | Literal["fleet", "string"]
type Threshold = float | dict[str, float] | pd.Series
type Trim = Literal["fleet", "none", "oracle", "nominal_arl0", "own_history"]
type Detector = Callable[..., pd.DataFrame]

_EPS = np.finfo(float).eps


# ─── Residuals and helpers ────────────────────────────────────────────────────


def _peer_groups(units: pd.Index, groups: Groups) -> pd.Series:
    """unit -> peer group; "string" = unit name without its last ".n" (module "1.3.15" -> string "1.3")."""
    if groups == "fleet":
        return pd.Series("fleet", index=units)
    if groups == "string":
        return pd.Series(units.str.rsplit(".", n=1).str[0], index=units)
    missing = units.difference(pd.Index(list(groups)))
    if len(missing):
        raise ValueError(f"groups has no peer group for units {list(missing)[:5]}")
    return pd.Series([groups[u] for u in units], index=units)


@validated
def peer_residuals(
    X: pd.DataFrame,
    feature: str = "Values",
    groups: Groups = "string",
    low_energy_gate: bool = False,
) -> pd.DataFrame:
    """Return the peer residual r_t,i = y_t,i / median_{j in G(i)} y_t,j - 1 (time x unit).

    The peer median includes unit i and skips missing units. A common factor y_t,i -> f_t y_t,i (weather, season,
    fleet-wide soiling) cancels. Where the peer median is zero, negative or missing (night-like, snow-covered or
    missing days) or y is missing, r is NaN: the ratio carries no information there, and every detector holds its
    state on NaN days.

    Parameters
        ----------
        X:
            fleet frame, time x (feature, unit).
        feature:
            feature level with the normalised daily yield (PV: module energy "Values").
        groups:
            peer groups: "string" (module name minus its last ".n"), "fleet" (all units) or a unit -> group mapping.
        low_energy_gate:
            also set r to NaN on days whose fleet-median ``feature`` is below the ``GATE_QUANTILE`` quantile of the
            fleet-median series over the trailing ``GATE_WINDOW`` days, that day included (causal).

    Returns
        -------
        pd.DataFrame, time x unit, float (NaN = no residual that day).
    """
    y = X.xs(feature, level=0, axis=1).astype(float)
    peer = y.T.groupby(_peer_groups(y.columns, groups)).transform("median").T
    r = (y / peer.where(peer > 0)) - 1
    if low_energy_gate:
        fleet_median = y.median(axis=1)
        cut = fleet_median.rolling(GATE_WINDOW, min_periods=1).quantile(GATE_QUANTILE)
        r = r.mask(fleet_median < cut, axis=0)
    return r


def _check_order(X_history: pd.DataFrame, X_monitor: pd.DataFrame | None) -> None:
    if X_monitor is not None and len(X_monitor) and len(X_history) and X_monitor.index[0] <= X_history.index[-1]:
        raise ValueError("X_monitor must start after the last day of X_history")


def _residuals(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None,
    feature: str,
    groups: Groups,
    low_energy_gate: bool,
    centre: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residuals of the history and of the monitored days; the gate's trailing window runs over both.

    ``centre`` subtracts each unit's own history median residual (its static level relative to the peers, e.g.
    mismatch or static shading), so the detectors look for changes from the unit's baseline (risk adjustment).
    """
    _check_order(X_history, X_monitor)
    full = X_history if X_monitor is None else pd.concat([X_history, X_monitor])
    r = peer_residuals(full, feature, groups, low_energy_gate)
    r_hist = r.iloc[: len(X_history)]
    if centre:
        r = r - r_hist.median()
        r_hist = r.iloc[: len(X_history)]
    return r_hist, (r_hist if X_monitor is None else r.iloc[len(X_history) :])


def _default(fn, name: str, fallback):
    """Default of keyword ``name`` in ``fn``'s signature (validated wrappers keep it), else ``fallback``."""
    param = inspect.signature(fn).parameters.get(name)
    return fallback if param is None or param.default is inspect.Parameter.empty else param.default


SCALE_FLOOR = 0.1
"""Per-unit scales are floored at this share of the fleet median scale (see ``_robust_sigma``)."""


def _robust_sigma(r: pd.DataFrame) -> pd.Series:
    """Per-unit 1.4826 * MAD around the unit's median (NaN skipped), floored at ``SCALE_FLOOR`` x the fleet median.

    The floor matters in small peer groups: a unit that IS its group's median on most history days has a residual of
    exactly 0 there, so its MAD is 0 and its standardised statistic explodes (E14: one 9069 string held up to 71 % of
    the conformal pool's alarm slots).
    """
    sigma = (MAD_TO_SIGMA * r.sub(r.median()).abs().median()).fillna(0)
    return sigma.clip(lower=max(SCALE_FLOOR * float(sigma[sigma > 0].median()) if (sigma > 0).any() else 0.0, _EPS))


def _pooled_sigma(r: pd.DataFrame) -> float:
    """1.4826 * MAD of all residuals of all units pooled (NaN skipped)."""
    values = r.to_numpy().ravel()
    values = values[~np.isnan(values)]
    if not len(values):
        raise ValueError("no valid residuals in the history")
    return max(float(MAD_TO_SIGMA * np.median(np.abs(values - np.median(values)))), _EPS)


def _shrunk_sigma(r: pd.DataFrame, shrink: float) -> pd.Series:
    """sigma_i* = sqrt((1 - shrink) sigma_i^2 + shrink sigma_bar^2), sigma_bar = fleet median of sigma_i."""
    sigma = _robust_sigma(r)
    return np.sqrt((1 - shrink) * sigma**2 + shrink * sigma.median() ** 2)


def _daily_scale(r: pd.DataFrame) -> pd.Series:
    """s_t = 1.4826 * MAD across all units of r at day t (cross-sectional, so causal); NaN on gated days."""
    return (MAD_TO_SIGMA * r.sub(r.median(axis=1), axis=0).abs().median(axis=1)).clip(lower=_EPS)


def _sigma(r_hist: pd.DataFrame, r_x: pd.DataFrame, scale: str, shrink: float) -> pd.DataFrame:
    """Scale of r_x (time x unit): sigma_i* from the history ("history") or rho_i* s_t ("daily").

    "daily": rho_i = 1.4826 MAD over the history of r_i,t / s_t (the unit's noise relative to the fleet's that
    day), shrunk toward the fleet median like sigma_i*; s_t is the cross-sectional scale of the day itself.
    """
    if scale == "history":
        sigma = _shrunk_sigma(r_hist, shrink)
        return pd.DataFrame(np.broadcast_to(sigma.to_numpy(), r_x.shape), index=r_x.index, columns=r_x.columns)
    rho = _shrunk_sigma(r_hist.div(_daily_scale(r_hist), axis=0), shrink)
    return pd.DataFrame(np.outer(_daily_scale(r_x).to_numpy(), rho.to_numpy()), index=r_x.index, columns=r_x.columns)


def _unit_thresholds(threshold: Threshold, units: pd.Index) -> np.ndarray:
    """Broadcast a scalar or per-unit threshold to an array aligned with ``units``."""
    if isinstance(threshold, int | float):
        return np.full(len(units), float(threshold))
    series = pd.Series(threshold, dtype=float)
    missing = units.difference(series.index)
    if len(missing):
        raise ValueError(f"threshold has no value for units {list(missing)[:5]}")
    return series.reindex(units).to_numpy()


def _hold(cond: pd.DataFrame, n: int) -> pd.DataFrame:
    """On-delay: alarm when ``cond`` held on the last n valid days; NaN days hold the counter and the alarm."""
    values = cond.to_numpy(dtype=float)
    count = np.zeros(values.shape[1])
    out = np.zeros(values.shape, dtype=bool)
    for t, row in enumerate(values):
        valid = ~np.isnan(row)
        count = np.where(valid, np.where(row > 0, count + 1, 0), count)
        out[t] = count >= n
    return pd.DataFrame(out, index=cond.index, columns=cond.columns)


def _condition(mask: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """1.0 / 0.0 where ``valid``, NaN elsewhere (input for ``_hold``)."""
    return mask.astype(float).where(valid)


def _lower_cusum(z: np.ndarray, kappa: np.ndarray, h: np.ndarray, llr: bool = False) -> np.ndarray:
    """Latched one-sided lower CUSUM; NaN z holds S and the alarm state. ``kappa``: per unit, or time x unit.

    Increment -z_t - kappa (z-form, SPEC3) or 2 kappa (-z_t - kappa) (``llr``: the log-likelihood ratio of a deficit
    delta_min = 2 kappa sigma under N(0, sigma^2), i.e. Page's CUSUM in LLR units; equal to the z-form scaled by
    2 kappa per unit). A ticket opens when S_t > h and stays open until S returns to 0 (the statistic "resets");
    while it is open S is capped at h, so it closes a few in-control days after the deficit ends instead of after
    the whole accumulated excess has drained. Up to the first alarm this is Page's CUSUM exactly.
    """
    kappa = np.broadcast_to(kappa, z.shape)
    s = np.zeros(z.shape[1])
    is_open = np.zeros(z.shape[1], dtype=bool)
    out = np.zeros(z.shape, dtype=bool)
    for t, zt in enumerate(z):
        valid = ~np.isnan(zt)
        step = -np.nan_to_num(zt) - kappa[t]
        if llr:
            step = 2 * kappa[t] * step
        s = np.where(valid, np.maximum(0.0, s + step), s)
        is_open = np.where(valid, np.where(is_open, s > 0, s > h), is_open)
        s = np.where(is_open, np.minimum(s, h), s)
        out[t] = is_open
    return out


def _frame(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(values, index=like.index, columns=like.columns)


# ─── Ticket counting ──────────────────────────────────────────────────────────


def _ticket_counts(alarms: pd.DataFrame, exclude: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per unit: tickets not overlapping an excluded day, and unit-months of non-excluded days."""
    a = alarms.to_numpy(dtype=bool)
    ex = np.zeros(a.shape, dtype=bool) if exclude is None else exclude.reindex_like(alarms).fillna(False).to_numpy(bool)
    starts = a & ~np.vstack([np.zeros((1, a.shape[1]), dtype=bool), a[:-1]])
    run_id = np.cumsum(starts, axis=0) * a  # 1, 2, ... per run of each unit, 0 outside runs
    counts = np.zeros(a.shape[1])
    for i in range(a.shape[1]):
        runs = run_id[:, i]
        tainted = np.unique(runs[ex[:, i] & (runs > 0)])
        counts[i] = starts[:, i].sum() - len(tainted)
    months = (~ex).sum(axis=0) / DAYS_PER_MONTH
    return counts, months


@validated
def ticket_rate(alarms: pd.DataFrame, exclude: pd.DataFrame | None = None) -> float:
    """Return the fleet's tickets per 100 unit-months; a ticket = maximal run of consecutive alarm days of a unit.

    On a fault-free fleet every ticket is false, so this is the false-ticket rate. Tickets that overlap an
    excluded unit-day are not counted, and excluded unit-days do not count as exposure.

    Parameters
        ----------
        alarms:
            bool frame, time x unit (consecutive rows = consecutive days).
        exclude:
            optional bool frame, time x unit (missing cells = not excluded).

    Returns
        -------
        float (0 when nothing is exposed).
    """
    counts, months = _ticket_counts(alarms, exclude)
    return float(100 * counts.sum() / months.sum()) if months.sum() > 0 else 0.0


@validated
def unit_ticket_rates(alarms: pd.DataFrame, exclude: pd.DataFrame | None = None) -> pd.Series:
    """Return each unit's own tickets per 100 unit-months (``ticket_rate`` per unit; NaN if not exposed).

    Parameters
        ----------
        alarms:
            bool frame, time x unit.
        exclude:
            optional bool frame, time x unit.

    Returns
        -------
        pd.Series, unit -> rate.
    """
    counts, months = _ticket_counts(alarms, exclude)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(100 * counts / np.where(months > 0, months, np.nan), index=alarms.columns)


# ─── Our method ───────────────────────────────────────────────────────────────


def _cusum_inputs(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None,
    delta_min: float,
    shrink: float,
    groups: Groups,
    feature: str,
    low_energy_gate: bool,
    scale: str,
    centre: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """z = r / sigma and kappa = delta_min / (2 sigma) on the monitored days (``_sigma``; parameters from history)."""
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, centre)
    sigma = _sigma(r_hist, r_mon, scale, shrink)
    return r_mon / sigma, delta_min / (2 * sigma)


@validated
def fleet_cusum(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    budget: PositiveFloat = 1.0,
    delta_min: PositiveFloat = 0.05,
    shrink: Fraction = 0.5,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    scale: Literal["history", "daily"] = "history",
    llr: bool = False,
    trim: Trim = "fleet",
    faulty: list[str] | pd.DataFrame | None = None,
    centre: bool = True,
) -> pd.DataFrame:
    """Ours: fleet-calibrated peer-residual CUSUM (SPEC3 "Method" steps 1-4).

    1. Peer residual r (``peer_residuals``) with the low-energy gate.
    2. Per-unit robust scale sigma_i = 1.4826 MAD of r_i over the history, shrunk toward the fleet median
       sigma_bar: sigma_i* = sqrt((1 - shrink) sigma_i^2 + shrink sigma_bar^2) (fixed shrink = 0.5).
    3. Latched one-sided lower CUSUM on z = r / sigma_i* with kappa_i = delta_min / (2 sigma_i*), the reference
       value for a deficit of ``delta_min``; a ticket opens when S > h (see ``_lower_cusum``).
    4. h: ``threshold`` if given, else ``calibrate_threshold(..., trim=trim)`` on ``X_history`` for ``budget``.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames; sigma_i* and h come from ``X_history`` only. ``X_monitor=None`` runs on the history.
            The CUSUM starts at S = 0 on the first monitored day.
        threshold:
            decision interval h (scalar or per unit); None = calibrated.
        budget:
            false tickets per 100 unit-months targeted by the calibration.
        delta_min:
            smallest relative deficit of interest (0.05 = 5 % below the peer median).
        shrink:
            weight of sigma_bar in sigma_i*.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).
        scale:
            "history" = sigma_i* (SPEC3 step 2); "daily" = rho_i* s_t, the unit's relative noise from the history
            times the day's cross-sectional fleet scale (``_sigma``), for noise that varies with season.
        llr:
            LLR increments (``_lower_cusum``): one scalar h then gives every unit about the same in-control ARL
            (Lorden: ARL0 >= e^h), whereas in the z-form a common h favours false tickets on units with a small
            kappa_i (noisy units). False = the z-form of SPEC3.
        trim, faulty:
            calibration mode and its oracle input (``calibrate_threshold``).
        centre:
            subtract each unit's history median residual first (its static level vs the peers), so the CUSUM
            detects changes from the unit's own baseline; False = raw residual (SPEC3 as first written).

    Returns
        -------
        pd.DataFrame, time x unit, bool alarms on the monitored days.
    """
    if threshold is None:
        threshold = calibrate_threshold(
            "fleet_cusum",
            X_history,
            budget=budget,
            trim=trim,
            faulty=faulty,
            delta_min=delta_min,
            shrink=shrink,
            groups=groups,
            feature=feature,
            low_energy_gate=low_energy_gate,
            scale=scale,
            llr=llr,
            centre=centre,
        ).threshold
    z, kappa = _cusum_inputs(X_history, X_monitor, delta_min, shrink, groups, feature, low_energy_gate, scale, centre)
    h = _unit_thresholds(threshold, z.columns)
    return _frame(_lower_cusum(z.to_numpy(), kappa.to_numpy(), h, llr), z)


# ─── Baselines (same problem P) ───────────────────────────────────────────────


@validated
def peers_leloux(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    n: PositiveInt = 3,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Performance to peers (Leloux2014PerformanceToPeers); our reading for daily module data.

    P2P ratio q = y / peer median = 1 + r. Per unit, from the history: centre m_i = median q and sigma_R,i = RMS of
    (q - m_i) over the right half (q > m_i), i.e. the std of the mirrored right half, robust to the faulty (low)
    values. Daily condition q < m_i - k sigma_R,i (k = ``threshold``, default 3, the paper's 0.3 % type-I target);
    alarm after n consecutive valid days (default 3, SPEC3). Peers = the module's string here, not systems within
    10 km as in the paper.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames; m_i and sigma_R,i from the history.
        threshold:
            k (scalar or per unit); None = 3.
        n:
            on-delay in days.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).
        centre:
            subtract each unit's history median residual (as ``fleet_cusum``).

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate)
    k = _unit_thresholds(3.0 if threshold is None else threshold, r_mon.columns)
    centre = r_hist.median()
    above = r_hist.sub(centre).where(r_hist.gt(centre))
    sigma_right = np.sqrt((above**2).mean()).fillna(0).clip(lower=_EPS)
    limit = centre - k * sigma_right
    return _hold(_condition(r_mon.lt(limit), r_mon.notna()), n)


@validated
def rule_xy_split(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    y: PositiveInt = 7,
    y_major: PositiveInt = 3,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alarm days of the minor and of the major duration rule of Severiano2026RuleBasedPV, apart; our reading.

    Minor rule: q = y / peer median < 1 - x for ``y`` consecutive valid days (paper: 0.80 for 7 days). Major rule:
    q < 1 - 2x for ``y_major`` days (paper: 0.60 for 3 days). The single knob x = ``threshold`` (default 0.2) moves
    both cuts, so x = 0.2 gives the paper's pair. The paper's reference is a per-system physical expectation and it
    skips cloudy days; here the reference is the peer median (SPEC3) and the low-energy gate plays the role of the
    cloudy-day filter. The history is unused (rules need no training).

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames.
        threshold:
            x (scalar or per unit); None = 0.2.
        y, y_major:
            durations of the minor and major rules in days.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).

    Returns
        -------
        (minor, major): two time x unit bool frames; each rule's events are its own runs.
    """
    _, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate)
    x = _unit_thresholds(0.2 if threshold is None else threshold, r_mon.columns)
    valid = r_mon.notna()
    minor = _hold(_condition(r_mon.lt(-x), valid), y)
    major = _hold(_condition(r_mon.lt(-2 * x), valid), y_major)
    return minor, major


@validated
def rule_xy(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    y: PositiveInt = 7,
    y_major: PositiveInt = 3,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Days under a duration-rule alarm (minor or major), Severiano2026RuleBasedPV; see ``rule_xy_split``.

    Use this frame for days under alarm. Tickets come from ``rule_xy_tickets``: a major run that starts inside a
    minor run is its own event, which a ticket built from this union would swallow.

    Parameters
        ----------
        X_history, X_monitor, threshold, y, y_major, groups, feature, low_energy_gate:
            as ``rule_xy_split``.

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    minor, major = rule_xy_split(X_history, X_monitor, threshold, y, y_major, groups, feature, low_energy_gate)
    return minor | major


@validated
def rule_xy_tickets(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    y: PositiveInt = 7,
    y_major: PositiveInt = 3,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Tickets of the duration rule: one per run of the minor rule plus one per run of the major rule.

    The two event sets are separate, so tickets may overlap in time (a major run inside a minor run opens its own).

    Parameters
        ----------
        X_history, X_monitor, threshold, y, y_major, groups, feature, low_energy_gate:
            as ``rule_xy_split``.

    Returns
        -------
        DataFrame with ``TICKET_COLUMNS`` ordered by unit (as in the frames) and open.
    """
    minor, major = rule_xy_split(X_history, X_monitor, threshold, y, y_major, groups, feature, low_energy_gate)
    return tickets_of_event_sets([minor, major])


@validated
def tickets_of_event_sets(event_sets: list[pd.DataFrame]) -> pd.DataFrame:
    """Union of the ticket tables of several alarm-day frames of one fleet (same columns), ordered by unit and open.

    Parameters
        ----------
        event_sets:
            bool frames, time x unit; each frame's runs are separate tickets even where frames overlap.

    Returns
        -------
        DataFrame with ``TICKET_COLUMNS``.
    """
    order = {u: i for i, u in enumerate(event_sets[0].columns)}
    tickets = pd.concat([tickets_from_alarms(a.astype(bool)) for a in event_sets], ignore_index=True)
    key = tickets["unit"].map(order)
    return tickets.assign(_u=key).sort_values(["_u", "open"], kind="stable").drop(columns="_u").reset_index(drop=True)


@validated
def shewhart_ms(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    n: PositiveInt = 1,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    centre: bool = True,
) -> pd.DataFrame:
    """Multiple-stream Shewhart chart on peer residuals (meneces2008statistical, epprecht2011spc); our reading.

    One lower individuals chart per unit on r with a common in-control mean 0 (the peer reference) and a pooled
    sigma_bar = 1.4826 MAD of all history residuals (robust Phase I estimate). Alarm when r < -k sigma_bar
    (k = ``threshold``, default 3) on n consecutive valid days (default 1). Epprecht's sqrt((m-1)/m) factor and
    Šidák adjustment are left out: sigma_bar is estimated on the residuals themselves and the budget is set by
    calibration, not by an overall ARL0 design.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames; sigma_bar from the history.
        threshold:
            k (scalar or per unit); None = 3.
        n:
            on-delay in days.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, centre)
    k = _unit_thresholds(3.0 if threshold is None else threshold, r_mon.columns)
    limit = -k * _pooled_sigma(r_hist)
    return _hold(_condition(r_mon.lt(limit), r_mon.notna()), n)


@validated
def cusum_pooled(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    kappa: NonNegative = 0.5,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    centre: bool = True,
) -> pd.DataFrame:
    """Textbook CUSUM on peer residuals with a pooled sigma (Page 1954; mortell1995statistical lineage).

    The same latched lower CUSUM as ``fleet_cusum`` but on z = r / sigma_bar with one pooled robust
    sigma_bar = 1.4826 MAD of all history residuals, a fixed reference kappa (default 0.5, tuned to a 1 sigma
    shift) and h from a nominal in-control ARL (default 5, ARL0 ~ 465 days under normal z): no fleet calibration.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames; sigma_bar from the history.
        threshold:
            h (scalar or per unit); None = 5.
        kappa:
            reference value in units of sigma_bar.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).
        centre:
            subtract each unit's history median residual (as ``fleet_cusum``).

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, centre)
    h = _unit_thresholds(5.0 if threshold is None else threshold, r_mon.columns)
    z = r_mon.to_numpy() / _pooled_sigma(r_hist)
    return _frame(_lower_cusum(z, np.full(z.shape[1], float(kappa)), h), r_mon)


@validated
def conformal_peer(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    budget: PositiveFloat = 1.0,
    window: PositiveInt = 30,
    smooth: PositiveInt = 7,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    restandardise: bool = False,
) -> pd.DataFrame:
    """Fleet-referenced conformal peer monitor: the operator's budget sets the significance level directly.

    1. Peer residual r (``peer_residuals``), centred and scaled per unit with the history median and
       1.4826 MAD: z = (r - m_i) / s_i.
    2. Statistic T_t,i = trailing ``smooth``-day mean of z (a persistent deficit accumulates; NaN days skipped).
    3. At each day t the reference pool is the statistics of ALL units over the trailing ``window`` days
       (including t, so the test value is in the pool once). Lower-tail conformal p-value
       p_t,i = #{v in pool : v <= T_t,i} / |pool|; ``restandardise`` first scales each day's cross-section by its
       median and 1.4826 MAD (removes drift inside the window).
    4. Alarm when p_t,i <= alpha with alpha = budget / (100 * DAYS_PER_MONTH); tickets open only on alarm days.
       Guarantees (conformal guarantee note, removed, see commit 4c23c26): with ``window=1`` and day-t statistics
       exchangeable across units, P(p <= alpha) <= alpha, so a null unit's expected false tickets per 100 unit-months
       are <= ``budget``, and any increasing transform shared by the fleet that day (seasonal scale) leaves p
       unchanged. With ``window > 1`` the bound holds up to a factor lambda (serial dependence, drift in the window;
       measured, P1(d)).
       Deficit faults in the pool make a healthy unit's p-value larger (conservative); faults of either sign raise
       the level by at most 1 / (1 - faulty share). No threshold is fitted, unlike thresholds transferred from a
       burn-in (E11). The smallest attainable p is 1 / |pool|, so tiny budgets on small fleets give no alarms.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames; m_i, s_i from the history; the pool may reach back into the history.
        threshold:
            -log10(alpha) (scalar or per unit; larger = fewer alarms), overriding ``budget``; for matched calibration.
        budget:
            false tickets per 100 unit-months; alpha = budget / (100 * DAYS_PER_MONTH).
        window:
            days of fleet statistics in the reference pool.
        smooth:
            days in the trailing mean of z.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).
        restandardise:
            scale each day's statistics by their cross-unit median and 1.4826 MAD before pooling.

    Returns
        -------
        pd.DataFrame, time x unit, bool alarms on the monitored days.
    """
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate, True)
    r = r_hist if X_monitor is None else pd.concat([r_hist, r_mon])
    stat = (r / _robust_sigma(r_hist)).rolling(smooth, min_periods=max(1, smooth // 2)).mean()
    if restandardise:
        centre = stat.median(axis=1)
        spread = MAD_TO_SIGMA * stat.sub(centre, axis=0).abs().median(axis=1)
        stat = stat.sub(centre, axis=0).div(spread.where(spread > 0), axis=0)
    stat = stat.to_numpy()
    alpha = budget / (100 * DAYS_PER_MONTH) if threshold is None else 10.0 ** -_unit_thresholds(threshold, r.columns)
    alpha = np.broadcast_to(alpha, (r.shape[1],))
    start = 0 if X_monitor is None else len(r_hist)
    out = np.zeros((len(r) - start, r.shape[1]), dtype=bool)
    for t in range(start, len(r)):
        pool = stat[max(0, t - window + 1) : t + 1].ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        x = stat[t]
        ok = ~np.isnan(x)
        if not pool.size or not ok.any():
            continue
        p = np.searchsorted(pool, x[ok], side="right") / pool.size
        out[t - start, ok] = p <= alpha[ok]
    return _frame(out, r_mon)


@validated
def sign_test(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    window: PositiveInt = 30,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """Gabel-style sign test against the peers over a trailing window (Gabel2012LatentFault); our reading.

    Daily sign statistic S_t,i = mean over peers j != i of sign(y_t,i - y_t,j) (Gabel's mean unit vector of the
    differences, in one dimension). v_i = mean of S over the valid days in the trailing ``window`` days (T_i of
    them), v_hat = mean_j |v_j| within the group (Gabel's mean norm), gamma_i = |v_i| - v_hat. Gabel's bound gives
    p_i = min(1, (M + 1) exp(-T_i M gamma_i^2 / (2 (sqrt(M) + 2)^2))), M = group size. Alarm when v_i < -v_hat
    (a deficit, one-sided) and p_i < alpha, alpha = 10^-threshold (default threshold 2, Gabel's alpha = 0.01;
    negative values give alpha > 1, i.e. every deficit with gamma > 0). Gabel aggregates 5-min counters over a day;
    with daily data T = window days, so the default bound is very conservative. The history is unused.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames.
        threshold:
            -log10 alpha (scalar or per unit); None = 2.
        window:
            trailing window in days.
        groups, feature, low_energy_gate:
            residual options (``peer_residuals``).

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    _, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate)
    alpha = 10.0 ** -_unit_thresholds(2.0 if threshold is None else threshold, r_mon.columns)
    group_of = _peer_groups(r_mon.columns, groups)
    values = r_mon.to_numpy()
    sign = np.full(values.shape, np.nan)
    size = group_of.map(group_of.value_counts()).to_numpy()
    for g in group_of.unique():
        cols = np.flatnonzero(group_of.to_numpy() == g)
        block = values[:, cols]
        diff = np.sign(block[:, :, None] - block[:, None, :])  # t, i, j
        n_peers = np.sum(~np.isnan(block), axis=1, keepdims=True) - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            sign[:, cols] = np.where(np.isnan(block), np.nan, np.nansum(diff, axis=2) / n_peers)
    s = pd.DataFrame(sign, index=r_mon.index, columns=r_mon.columns)
    v = s.rolling(window, min_periods=1).mean()
    t_valid = s.notna().rolling(window, min_periods=1).sum()
    v_hat = v.abs().T.groupby(group_of).transform("mean").T
    gamma = (v.abs() - v_hat).clip(lower=0)
    m = size.astype(float)
    p = np.minimum(1.0, (m + 1) * np.exp(-t_valid * m * gamma**2 / (2 * (np.sqrt(m) + 2) ** 2)))
    alarms = v.lt(-v_hat) & p.lt(alpha)
    return _hold(_condition(alarms, s.notna()), 1)


_KNN_CACHE: dict[str, tuple[pd.Series, pd.DataFrame, dict[str, np.ndarray]]] = {}


def _digest(*frames: pd.DataFrame | None) -> str:
    h = hashlib.sha256()
    for f in frames:
        h.update(b"none" if f is None else pd.util.hash_pandas_object(f, index=True).to_numpy().tobytes())
        h.update(b"" if f is None else repr(list(f.columns)).encode())
    return h.hexdigest()


def _knn_scores(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, features: list[str], classifier: str
) -> tuple[pd.Series, pd.DataFrame, dict[str, np.ndarray]]:
    """c_hat_i, monitored decision scores and per-unit training scores of METHODS["fleet"]; memoised per data."""
    key = _digest(X_history, X_monitor) + repr((features, classifier))
    if key not in _KNN_CACHE:
        train = _pyod_layout(X_history.loc[:, X_history.columns.get_level_values(0).isin(features)])
        test = _pyod_layout(X_monitor.loc[:, X_monitor.columns.get_level_values(0).isin(features)])
        c_hat = pd.Series(estimate_outliers_rate(train, classifier=classifier))
        scores, train_scores = {}, {}
        for unit in test.columns.get_level_values(-1).unique():
            clf = _fit_model(train.xs(unit, level=-1, axis=1), classifier, 0.1)
            train_scores[unit] = np.asarray(clf.decision_scores_, dtype=float)
            scores[unit] = clf.decision_function(test.xs(unit, level=-1, axis=1)).astype(float)
        if len(_KNN_CACHE) > 8:
            _KNN_CACHE.clear()
        _KNN_CACHE[key] = (c_hat, pd.DataFrame(scores, index=X_monitor.index), train_scores)
    return _KNN_CACHE[key]


@validated
def knn_chat(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    threshold: Threshold | None = None,
    n: PositiveInt = 3,
    features: list[str] | None = None,
    classifier: str = "K Nearest Neighbors",
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> pd.DataFrame:
    """The old framing scored on problem P: per-unit KNN with the fleet c_hat_i (baselines.METHODS["fleet"]).

    Same pipeline as ``baselines.fleet``: a pooled detector on the history gives c_hat_i
    (``estimate_outliers_rate``); one detector per unit is fitted on the unit's history; a day alarms when its
    decision score exceeds the (1 - c_i) quantile of the unit's training scores, which is PyOD's own threshold for
    contamination c_i. The knob scales c_hat: c_i = clip(c_hat_i / threshold, 1e-5, 0.5) (default 1 = the fleet
    method exactly), so larger = fewer alarms. Alarm after n consecutive valid days (default 3). Features:
    ``features`` (default "Values" and "Yields" when present). Gated days (``groups``/``feature`` residual NaN)
    hold the on-delay. The fitted scores are memoised per data, so threshold bisection is cheap.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames.
        threshold:
            divisor of c_hat (scalar or per unit); None = 1.
        n:
            on-delay in days.
        features:
            feature levels the detectors see.
        classifier:
            base detector name understood by ``pick_model``.
        groups, feature, low_energy_gate:
            define the gated days (``peer_residuals``).

    Returns
        -------
        pd.DataFrame, time x unit, bool.
    """
    _, r_mon = _residuals(X_history, X_monitor, feature, groups, low_energy_gate)
    available = list(X_history.columns.get_level_values(0).unique())
    features = features or [f for f in ("Values", "Yields") if f in available] or available[:1]
    c_hat, scores, train_scores = _knn_scores(
        X_history, X_history if X_monitor is None else X_monitor, features, classifier
    )
    units = r_mon.columns
    divisor = _unit_thresholds(1.0 if threshold is None else threshold, units)
    c = np.clip(c_hat.reindex(units).to_numpy() / divisor, MIN_CONTAMINATION, MAX_CONTAMINATION)
    cut = np.array([np.percentile(train_scores[u], 100 * (1 - ci)) for u, ci in zip(units, c, strict=True)])
    raw = scores[units].gt(cut)
    valid = r_mon.notna() if low_energy_gate else pd.DataFrame(True, index=r_mon.index, columns=units)
    return _hold(_condition(raw, valid), n)


PEER_METHODS: dict[str, Detector] = {
    "fleet_cusum": fleet_cusum,
    "peers_leloux": peers_leloux,
    "rule_xy": rule_xy,
    "shewhart_ms": shewhart_ms,
    "cusum_pooled": cusum_pooled,
    "sign_test": sign_test,
    "knn_chat": knn_chat,
    "conformal_peer": conformal_peer,
}
"""Problem-P detector name -> function ``fn(X_history, X_monitor=None, threshold=None, **params) -> alarms``."""

_LOWER: dict[str, float] = {"sign_test": -3.0, "knn_chat": 1e-3}
"""Smallest threshold tried by the bisections (default 0); sign_test's knob is -log10 alpha, knn_chat's a divisor."""

_DEFAULT: dict[str, float] = {
    "fleet_cusum": 5.0,
    "peers_leloux": 3.0,
    "rule_xy": 0.2,
    "shewhart_ms": 3.0,
    "cusum_pooled": 5.0,
    "sign_test": 2.0,
    "knn_chat": 1.0,
    "conformal_peer": 3.5,  # -log10(alpha) at a budget of ~1 per 100 unit-months
}
"""Starting upper bracket of the bisections (the published defaults; fleet_cusum: the textbook h = 5)."""


# ─── Calibration ──────────────────────────────────────────────────────────────


def _resolve(method: str | Detector) -> tuple[str, Detector]:
    if not isinstance(method, str):
        return str(getattr(method, "__name__", "custom")), method
    if method not in PEER_METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(PEER_METHODS)}")
    return method, PEER_METHODS[method]


def _bisect(
    rates: Callable[[np.ndarray], np.ndarray], size: int, lower: float, upper: float, budget: float, steps: int = 40
) -> np.ndarray:
    """Smallest threshold(s) with rate <= budget, for ``size`` independent thresholds (rate decreasing in each).

    The upper bracket doubles until the rate is within budget (at most 30 times; if it never is, the largest value
    tried is returned). If the lower bracket is already within budget it is returned.
    """
    lo, hi = np.full(size, lower), np.full(size, max(upper, lower + 1.0))
    ok_lo = rates(lo) <= budget
    for _ in range(30):
        ok_hi = rates(hi) <= budget
        if ok_hi.all():
            break
        hi = np.where(ok_hi, hi, lower + 2 * (hi - lower))
    for _ in range(steps):
        mid = (lo + hi) / 2
        ok = rates(mid) <= budget
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
    return np.where(ok_lo, lower, hi)


def _dilate(mask: np.ndarray, width: int) -> np.ndarray:
    """Extend True cells by ``width`` rows forward and backward (per column)."""
    out = mask.copy()
    for shift in range(1, width + 1):
        out[shift:] |= mask[:-shift]
        out[:-shift] |= mask[shift:]
    return out


def _fleet_trim(r: pd.DataFrame, k: float, window: int, scale: str) -> tuple[pd.DataFrame, float]:
    """Unit-days presumed faulty from the fleet's empirical null; returns (mask, pi_hat = share of flagged units).

    m_i,t = centred rolling median (``window`` days, at least half of them valid) of z = r / sigma (``_sigma``
    with the detector's ``scale``, shrink 0.5); W_i = min_t m_i,t is unit i's worst window. The null is the fleet
    of worst windows: a unit is flagged when W_i < median_j W_j - k 1.4826 MAD_j W_j (majority of units normal
    over the history), and its days with m_i,t below that cut, dilated by ``window`` days on each side, are
    trimmed.
    """
    z = r / _sigma(r, r, scale, 0.5)
    m = z.rolling(window, center=True, min_periods=max(window // 2, 1)).median()
    worst = m.min()
    centre = worst.median()
    cut = centre - k * MAD_TO_SIGMA * (worst - centre).abs().median()
    mask = _dilate(m.lt(cut).to_numpy(), window)
    return pd.DataFrame(mask, index=r.index, columns=r.columns), float(worst.lt(cut).mean())


def _siegmund_h(kappa: np.ndarray, arl0: float) -> np.ndarray:
    """h with Siegmund's ARL0(h) = (exp(2 k b) - 2 k b - 1) / (2 k^2) = arl0, b = h + 1.166 (lower CUSUM, N(0,1))."""

    def arl(h: np.ndarray) -> np.ndarray:
        k = np.maximum(kappa, 1e-6)
        x = np.minimum(2 * k * (h + SIEGMUND_SHIFT), 700.0)
        return (np.exp(x) - x - 1) / (2 * k**2)

    # ARL increases in h: the smallest h with "rate" 1 / ARL <= 1 / arl0
    return _bisect(lambda h: 1 / arl(h), len(kappa), 0.0, 5.0, 1 / arl0, steps=60)


class Calibration(BaseModel):
    """Result of ``calibrate_threshold``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    trim: str
    threshold: float | dict[str, float]
    """Scalar, or per unit for trim = "own_history" and fleet_cusum's "nominal_arl0"."""
    budget: float
    rate: float
    """Ticket rate the threshold gives on the kept part of the history (NaN for "nominal_arl0": no replay)."""
    faulty_share: float
    """pi_hat: share of units trimmed (whole or in part)."""
    trimmed_share: float
    """Share of history unit-days excluded from the replay."""


@validated
def calibrate_threshold(
    method: str | Detector = "fleet_cusum",
    X_history: pd.DataFrame | None = None,
    budget: PositiveFloat = 1.0,
    trim: Trim = "fleet",
    faulty: list[str] | pd.DataFrame | None = None,
    k: PositiveFloat = 3.0,
    window: Annotated[int, Field(ge=2)] = 14,
    **params: Any,
) -> Calibration:
    """Return a label-free threshold of ``method`` for a false-ticket budget, from contaminated history only.

    The fleet replaces a clean Phase I: the detector is replayed on the history (``method(X_history, None,
    threshold)``, in-sample), the unit-days presumed faulty are removed, and the threshold is bisected so that the
    ticket rate of what remains equals ``budget`` (the smallest threshold with rate <= budget). Modes (``trim``):

    - "fleet" (ours): presumed-faulty unit-days from the fleet's empirical null of worst-window residuals
      (``_fleet_trim``: rolling ``window``-day median of z, cut at median - ``k`` 1.4826 MAD across units' worst
      windows). Tickets touching a trimmed unit-day do not count, nor do trimmed days as exposure. pi_hat = share
      of units with any trimmed day. Trimming windows, not whole units, catches 7-60-day episodes that barely move
      a unit's whole-history median, and keeps the clean days of an episodic unit in the replay.
    - "none": pi_hat = 0, the untrimmed pooled replay (bracket: what trimming buys).
    - "oracle": the true faulty units (``faulty`` = list of units, trimmed whole) or unit-days (``faulty`` = bool
      frame, dilated by ``window`` days as in "fleet") (bracket: the best trimming could do).
    - "nominal_arl0": no replay; h from Siegmund's ARL0 approximation for the CUSUM detectors, the per-unit
      target ARL0 = 100 months / budget, assuming z ~ N(0, 1) i.i.d. after robust scaling (fleet_cusum: per unit,
      since kappa_i differs, with the median kappa_i,t when scale = "daily"; cusum_pooled: scalar).
    - "own_history": each unit's threshold bisected on its own history replay only (no pooling; the
      self-starting analogue). With a short history this is the threshold just above the unit's own worst value.

    Assumptions of "fleet": most units are normal over the history (the null is the fleet's median behaviour);
    after per-unit robust scaling the in-control residuals are exchangeable across units, so the kept unit-days
    estimate one common ticket rate; faults are deficits deep and long enough to move a window median beyond the
    fleet's null spread (shallow or intermittent faults stay in the replay and make h conservative); the history
    is representative of the monitored season (else adherence drifts by month).

    Parameters
        ----------
        method:
            ``PEER_METHODS`` name or a detector with the same signature.
        X_history:
            fleet frame used for calibration (burn-in or expanding window; never the monitored days).
        budget:
            false tickets per 100 unit-months.
        trim:
            calibration mode (above).
        faulty:
            true faulty units or unit-days, for trim = "oracle" only.
        k, window:
            null cut (robust z across units) and window of the "fleet" trimming.
        **params:
            passed to the detector (and ``groups``, ``feature``, ``low_energy_gate`` to the trimming residuals).

    Returns
        -------
        Calibration with the threshold, the replay rate and the trimmed shares.
    """
    if X_history is None:
        raise ValueError("calibrate_threshold needs X_history")
    name, fn = _resolve(method)
    residual_opts = {
        "feature": params.get("feature", "Values"),
        "groups": params.get("groups", "string"),
        "low_energy_gate": params.get("low_energy_gate", True),
        # trim on the same (centred or raw) residuals the detector sees
        "centre": params.get("centre", _default(fn, "centre", False)),
    }
    r_hist, _ = _residuals(X_history, None, **residual_opts)
    units = r_hist.columns

    if trim == "nominal_arl0":
        arl0 = 100 * DAYS_PER_MONTH / budget
        if name == "fleet_cusum":
            sigma = _sigma(r_hist, r_hist, params.get("scale", "history"), params.get("shrink", 0.5))
            kappa = (params.get("delta_min", 0.05) / (2 * sigma)).median().to_numpy()  # "daily": typical kappa_i,t
            h = _siegmund_h(kappa, arl0)
            if params.get("llr", False):
                h = 2 * kappa * h  # the same CUSUM in LLR units
            threshold: float | dict[str, float] = dict(zip(map(str, units), map(float, h), strict=True))
        elif name == "cusum_pooled":
            threshold = float(_siegmund_h(np.array([float(params.get("kappa", 0.5))]), arl0)[0])
        else:
            raise ValueError(f"nominal_arl0 needs a CUSUM detector (fleet_cusum, cusum_pooled), not {name!r}")
        return Calibration(
            method=name, trim=trim, threshold=threshold, budget=budget, rate=float("nan"), faulty_share=0.0,
            trimmed_share=0.0,
        )  # fmt: skip

    exclude = pd.DataFrame(False, index=r_hist.index, columns=units)
    share = 0.0
    if trim == "fleet":
        exclude, share = _fleet_trim(r_hist, k, window, params.get("scale", "history"))
    elif trim == "oracle":
        if faulty is None:
            raise ValueError('trim="oracle" needs the true faulty units or unit-days in `faulty`')
        if isinstance(faulty, pd.DataFrame):
            mask = faulty.reindex(index=r_hist.index, columns=units).fillna(False).to_numpy(bool)
            exclude = pd.DataFrame(_dilate(mask, window), index=r_hist.index, columns=units)
        else:
            exclude.loc[:, units.isin(faulty)] = True
        share = float(exclude.any().mean())

    def replay(thr: np.ndarray, per_unit: bool) -> np.ndarray:
        value: Threshold = dict(zip(units, thr, strict=True)) if per_unit else float(thr[0])
        alarms = fn(X_history, None, threshold=value, **params)
        if per_unit:
            return np.nan_to_num(unit_ticket_rates(alarms, exclude).to_numpy(), nan=0.0)
        return np.array([ticket_rate(alarms, exclude)])

    lower, upper = _LOWER.get(name, 0.0), _DEFAULT.get(name, 1.0)
    if trim == "own_history":
        thr = _bisect(lambda t: replay(t, True), len(units), lower, upper, budget)
        threshold = dict(zip(map(str, units), map(float, thr), strict=True))
        rate = ticket_rate(fn(X_history, None, threshold=threshold, **params), exclude)
    else:
        thr = _bisect(lambda t: replay(t, False), 1, lower, upper, budget)
        threshold = float(thr[0])
        rate = float(replay(thr, False)[0])
    return Calibration(
        method=name,
        trim=trim,
        threshold=threshold,
        budget=budget,
        rate=float(rate),
        faulty_share=share,
        trimmed_share=float(exclude.to_numpy().mean()),
    )


@validated
def matched_threshold(
    method: str | Detector,
    X_history: pd.DataFrame,
    X_monitor_clean: pd.DataFrame | None = None,
    budget: PositiveFloat = 1.0,
    exclude: list[str] | None = None,
    **params: Any,
) -> float:
    """Return the oracle-matched threshold: the false-ticket rate on a fault-free copy equals ``budget``.

    Bisection (``_bisect``) on the scalar ``threshold`` for the smallest value whose ticket rate on
    ``method(X_history, X_monitor_clean, threshold, **params)`` is <= ``budget``. On the fault-free (uninjected)
    copy every ticket is false, except on units the caller excludes (e.g. a pre-registered list of real
    underperformers of the uninjected PV fleet).

    Parameters
        ----------
        method:
            ``PEER_METHODS`` name or a detector with the same signature.
        X_history, X_monitor_clean:
            the fault-free fleet split; ``X_monitor_clean=None`` scores the history itself.
        budget:
            false tickets per 100 unit-months.
        exclude:
            units left out of the count and the exposure.
        **params:
            passed to the detector.

    Returns
        -------
        float threshold.
    """
    name, fn = _resolve(method)

    def rates(thr: np.ndarray) -> np.ndarray:
        alarms = fn(X_history, X_monitor_clean, threshold=float(thr[0]), **params)
        if exclude:
            alarms = alarms.loc[:, ~alarms.columns.isin(exclude)]
        return np.array([ticket_rate(alarms)])

    return float(_bisect(rates, 1, _LOWER.get(name, 0.0), _DEFAULT.get(name, 1.0), budget)[0])
