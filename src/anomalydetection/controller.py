"""Label-free ticket-budget controller for a fleet detector, its plug-in statistics and its online baselines.

The operator gives a budget B: tickets per 100 unit-months, true and false together. Any daily per-unit score z
(time x unit; LOWER = worse; NaN = no value that day, every state holds) is turned into tickets with one fleet-wide
cut k_t: a ticket opens after ``n`` consecutive valid days with z < -k_t (on-delay) and closes after ``off_delay``
consecutive valid days with z >= -k_t (off-delay). The target is r* = B / (100 DAYS_PER_MONTH) openings per
unit-day (DAYS_PER_MONTH = 365.25 / 12). Everything here takes the score as given, so the controller is
statistic-agnostic: ``fleet_score`` supplies several statistics, each with its original rule as a fixed cut.

Closed loop (``ticket_controller``; fleet monitor theorem note sec. 1, Thm 1, Thm 2, removed, see commit f3ab13d).
With N units, eta = gain / (r* N DAYS_PER_MONTH) and O_t = charged openings, N_t = units with a valid score on day t,

    k_{t+1} = Pi(k_t + eta (O_t - r* N_t)),

so ``gain`` is the rise of k caused by one month's worth of target tickets in excess. Saturation modes:

- ``"block"`` (L_fm, ``fleetmon.fleet_monitor`` default): Pi = max(k_min, .); no ticket opens while k_t >= k_max.
- ``"deep"`` (L_dp, ``deep_priority=True``): as block, plus a deep counter of consecutive valid days with
  z < -k_max; a deep opening (n such days) is made whatever k_t is, takes precedence and is NEVER charged; tickets
  release at -min(k_t, k_max). Detection below -k_max is unconditional (Thm 2a); its cost is the deep-run count.
- ``"project"`` (L_pr, anti-windup): Pi = projection onto [k_min, k_max]; openings are never blocked and all are
  charged; the clip at k_max (c+) is recorded. Detection below -k_max is unconditional as well (Thm 2a).

Excess identity (exact, any data): sum_t (O_t - r* N_t) = (k_end - k_start + C+ - C-) / eta, with C- the total
rise added by the k_min clamp and C+ the total cut by the k_max projection. Window bound (Thm 1), for every window
W = [s, e] of days: sum_W (O_t - r* N_t) <= (k_max - k_min) / eta + o_e (block, deep; o_e = the largest daily
charged excess (O_t - r* N_t)+ up to e), and <= (k_max - k_min) / eta + sum_W c+_t / eta (project). The slack
(k_max - k_min) / eta is (k_max - k_min) / gain months of the fleet's budget (``slack_months``). ``window_margin``
evaluates the bound on every window of a run.

Open-loop and online-conformal baselines (``open_loop``, ``aci``, ``conformal_pid``) use the SAME ticket logic
(on-delay, off-delay, NaN hold, no blocking) and the same r*; they differ only in how k_t is chosen. Each sets k_t
before seeing day t (causal).

Prior art. ACI (Gibbs2021AdaptiveConformal) and conformal PID (Angelopoulos2023ConformalPID) adapt a threshold to
hold a long-run point-level miscoverage rate. Our loop is the "quantile tracking" step of conformal PID applied to
the cut, q_t = k_t on the score s = -z, with three differences: (i) the error is event-level, the count of
ticket OPENINGS O_t (runs of n valid exceedance days that start a ticket) against r* N_t, not the point-level
exceedance share; (ii) saturation (block / deep / project) bounds k and decides who pays for deep faults;
(iii) the on/off-delays make the ticket a latched event, so one fault costs one opening, not one error per day.
"""

import math
import warnings
from collections import deque
from collections.abc import Callable
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from scipy.special import ndtri

from anomalydetection._validation import NonNegative, OpenFraction, validated
from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.episodes import DAYS_PER_MONTH, tickets_from_alarms
from anomalydetection.peer import _EPS, Groups, _residuals, _robust_sigma, peer_residuals

type Saturation = Literal["block", "deep", "project"]
type Statistic = Literal["daily_z", "leloux", "rule_xy", "conformal_rank", "fast"]

STATISTICS: tuple[Statistic, ...] = ("daily_z", "leloux", "rule_xy", "conformal_rank", "fast")
WARM_MIN_DAYS = 30
"""History days with a defined statistic needed for the warm start of k."""
RULE_XY_MINOR = 7
"""rule_xy: days of the minor rule (q < 1 - x), Severiano2026RuleBasedPV."""
RULE_XY_MAJOR = 3
"""rule_xy: days of the major rule (q < 1 - 2x)."""
ACI_GAMMA = 0.005
"""Gibbs & Candes (2021) step size used in their experiments."""

_DAILY = ["k", "opened", "charged", "deep", "exceed", "exposure", "lower_clip", "upper_clip"]


@validated
def target_rate(budget: PositiveFloat) -> float:
    """Return r* = B / (100 DAYS_PER_MONTH), the target openings per unit-day of B tickets per 100 unit-months.

    Parameters
        ----------
        budget:
            B, tickets per 100 unit-months.

    Returns
        -------
        float r*.
    """
    return budget / (100 * DAYS_PER_MONTH)


# ─── Loop (moved from fleetmon; fleetmon imports it, outputs unchanged) ───────


class LoopReport(BaseModel):
    """One loop's realised load and the terms of its deterministic bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    budget: float
    eta: float
    k_start: float
    k_end: float
    """k after the last day's update."""
    n_open: int
    exposure: float
    """Unit-days with a valid statistic (sum of N_t)."""
    excess: float
    """n_open - r* exposure; equals (k_end - k_start - lower_clip) / eta."""
    lower_clip: float
    """Total rise of k added by the k_min clamp (>= 0)."""
    bound: float
    """(k_max - k_min) / eta + N: bound on the excess over any window of days."""
    n_deep: int = 0
    """Deep-priority openings (not fed back, not in n_open)."""


def _loop(
    z: np.ndarray,
    budget: float,
    k0: float,
    k_min: float,
    k_max: float,
    gain: float,
    n: int,
    off_delay: int,
    fixed: bool = False,
    deep: bool = False,
    project: bool = False,
    trace: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, LoopReport]:
    """Saturating integral loop with on-delay ``n`` and off-delay; ``fixed`` holds k at k0 (warm-start probe).

    ``deep``: also open, unbudgeted, after ``n`` valid days with z < -k_max, and release at -min(k, k_max).
    ``project``: anti-windup, k projected onto [k_min, k_max], openings never blocked (L_pr; not with ``deep``).
    ``trace``: if given, filled with per-day arrays: opened, charged, deep, exceed, exposure, lower_clip, upper_clip.
    """
    if deep and project:
        raise ValueError("deep and project are exclusive")
    T, N = z.shape
    r_star = budget / (100 * DAYS_PER_MONTH)
    eta = gain / (r_star * N * DAYS_PER_MONTH)
    k = k_start = min(max(k0, k_min), k_max)
    cnt = np.zeros(N, dtype=int)
    dcnt = np.zeros(N, dtype=int)
    clear = np.zeros(N, dtype=int)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    ks = np.zeros(T)
    if trace is not None:
        trace.update({key: np.zeros(T) for key in _DAILY if key != "k"})
    n_open, n_deep, exposure, lower = 0, 0, 0.0, 0.0
    for t, row in enumerate(z):
        ks[t] = k
        valid = ~np.isnan(row)
        cond = valid & (row < -k)
        cnt = np.where(valid, np.where(cond, cnt + 1, 0), cnt)
        hold = valid & (row < -min(k, k_max)) if deep else cond
        clear = np.where(alarm & valid, np.where(hold, 0, clear + 1), clear)
        deep_opened = np.zeros(N, dtype=bool)
        if deep:  # deep takes precedence: a deep opening is never charged, whatever k
            dcnt = np.where(valid, np.where(valid & (row < -k_max), dcnt + 1, 0), dcnt)
            deep_opened = ~alarm & (dcnt >= n)
            opened = ~alarm & (cnt >= n) & (k < k_max) & ~deep_opened
            n_deep += int(deep_opened.sum())
            opened_any = opened | deep_opened
        else:
            opened = opened_any = ~alarm & (cnt >= n) & (project or k < k_max)
        alarm = (alarm & (clear < off_delay)) | opened_any
        clear = np.where(alarm, clear, 0)
        out[t] = alarm
        o, n_t = int(opened.sum()), float(valid.sum())
        n_open, exposure = n_open + o, exposure + n_t
        lo_t = up_t = 0.0
        if not fixed:
            raw = k + eta * (o - r_star * n_t)
            if project:
                cap = min(raw, k_max)
                up_t = raw - cap
                k = max(k_min, cap)
                lo_t = k - cap
            else:
                k = max(k_min, raw)
                lo_t = k - raw
            lower += lo_t
        if trace is not None:
            trace["opened"][t] = o + int(deep_opened.sum())
            trace["charged"][t] = o
            trace["deep"][t] = int(deep_opened.sum())
            trace["exceed"][t] = int(cond.sum())
            trace["exposure"][t] = n_t
            trace["lower_clip"][t] = lo_t
            trace["upper_clip"][t] = up_t
    report = LoopReport(
        budget=budget, eta=eta, k_start=k_start, k_end=k, n_open=n_open, exposure=exposure,
        excess=n_open - r_star * exposure, lower_clip=lower, bound=(k_max - k_min) / eta + N, n_deep=n_deep,
    )  # fmt: skip
    return out, ks, report


def _warm_k(z_hist: np.ndarray, budget: float, k0: float, k_min: float, k_max: float, n: int, off_delay: int) -> float:
    """Smallest k in [k_min, k_max] with fixed-k history opening rate <= r* (k0 if the history is too short)."""
    if int((~np.isnan(z_hist)).any(axis=1).sum()) < WARM_MIN_DAYS:
        return k0
    r_star = budget / (100 * DAYS_PER_MONTH)

    def rate(k: float) -> float:
        rep = _loop(z_hist, budget, k, k_min, k_max, 1.0, n, off_delay, fixed=True)[2]
        return rep.n_open / rep.exposure

    lo, hi = k_min, k_max
    if rate(lo) <= r_star:
        return lo
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rate(mid) <= r_star else (mid, hi)
    return hi


# ─── Results ──────────────────────────────────────────────────────────────────


class ControllerReport(BaseModel):
    """Realised load of one run and, for the closed loop, the terms of its identity and bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    """"ticket_controller", "open_loop", "aci" or "conformal_pid"."""
    saturation: Saturation | None
    budget: float
    r_star: float
    """Target openings per unit-day."""
    k_min: float | None
    k_max: float | None
    k_start: float
    k_end: float
    """Cut after the last day's update (may be +-inf for aci / conformal_pid)."""
    n_open: int
    """All openings (charged + deep)."""
    n_charged: int
    """Openings fed back to the loop (all openings except deep ones)."""
    n_deep: int
    exposure: float
    """Unit-days with a valid score (sum of N_t)."""
    excess: float
    """n_charged - r* exposure."""
    exceedances: int
    """Unit-days with z < -k_t (point-level errors)."""
    eta: float | None = None
    gain: float | None = None
    lower_clip: float = 0.0
    """Total rise of k added by the k_min clamp, C- (>= 0)."""
    upper_clip: float = 0.0
    """Total cut of k by the k_max projection, C+ (>= 0; project only)."""
    identity_error: float | None = None
    """|excess - (k_end - k_start + C+ - C-) / eta| (0 up to rounding)."""
    max_daily_excess: float | None = None
    """o = max_t (O_t - r* N_t)+, charged openings."""
    bound: float | None = None
    """Realised whole-horizon bound on the charged excess: (k_max - k_min) / eta + o (block, deep) or
    (k_max - k_min + C+) / eta (project)."""
    bound_a_priori: float | None = None
    """(k_max - k_min) / eta + N (block, deep; ``LoopReport.bound``); None for project (C+ depends on the path)."""
    slack_months: float | None = None
    """(k_max - k_min) / gain: the slack in months of the fleet's budget."""
    saturated_days: int | None = None
    """Days with k_t >= k_max."""
    point_error: float | None = None
    """aci / conformal_pid: sum over updating days of (err_t - target), err_t = exceedance share of the day."""
    point_bound: float | None = None
    """aci: Gibbs & Candes' bound (max(alpha_1, 1 - alpha_1) + gamma) / gamma on |point_error|."""


class ControllerResult(BaseModel):
    """Output of ``ticket_controller`` and the baselines on the scored days."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    alarms: pd.DataFrame
    """Open-ticket state, time x unit bool."""
    daily: pd.DataFrame
    """Per day: k (cut used), opened, charged, deep, exceed, exposure, lower_clip, upper_clip (+ method extras:
    aci "alpha"; conformal_pid "k_p", "k_i")."""
    tickets: pd.DataFrame
    """``episodes.TICKET_COLUMNS``: one row per ticket."""
    report: ControllerReport


class FleetScore(BaseModel):
    """A plug-in statistic as a score (lower = worse; a cut k alarms when score < -k)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    statistic: Statistic
    history: pd.DataFrame
    """Score on the history rows (time x unit), e.g. for ``warm_history``."""
    monitor: pd.DataFrame
    """Score on the monitored rows (time x unit)."""
    default_cut: float
    """The original rule's default knob as a cut on this score."""
    n: int
    """The original rule's on-delay (valid days)."""
    off_delay: int
    """The original rule's off-delay (valid days)."""


# ─── Gain design rule ─────────────────────────────────────────────────────────


@validated
def slack_months(gain: PositiveFloat, k_min: float, k_max: float) -> float:
    """Return the bound's slack (k_max - k_min) / eta in months of the fleet's budget: (k_max - k_min) / gain.

    The budgeted tickets per month are M = r* N DAYS_PER_MONTH = B N / 100, and eta = gain / M, so the slack
    (k_max - k_min) / eta = M (k_max - k_min) / gain tickets (Thm 1 of that theorem note). Example: k_min 2, k_max 8,
    gain 0.5 give 12 months of budget.

    Parameters
        ----------
        gain:
            rise of k per month's worth of excess target tickets.
        k_min, k_max:
            lower clamp and saturation level of the cut.

    Returns
        -------
        float, months of budget.
    """
    if not k_min < k_max:
        raise ValueError("k_min must be < k_max")
    return (k_max - k_min) / gain


@validated
def gain_for_slack(months: PositiveFloat, k_min: float, k_max: float) -> float:
    """Return the gain whose bound slack is ``months`` of budget: gain = (k_max - k_min) / months.

    Parameters
        ----------
        months:
            admissible excess over any window, in months of the fleet's budget.
        k_min, k_max:
            lower clamp and saturation level of the cut.

    Returns
        -------
        float gain.
    """
    if not k_min < k_max:
        raise ValueError("k_min must be < k_max")
    return (k_max - k_min) / months


# ─── Closed loop ──────────────────────────────────────────────────────────────


def _frame_like(values: np.ndarray, z: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(values, index=z.index, columns=z.columns)


def _check_scores(z: pd.DataFrame, warm_history: pd.DataFrame | None) -> None:
    if not isinstance(z.index, pd.DatetimeIndex) or not z.index.is_monotonic_increasing:
        raise ValueError("z.index must be a sorted DatetimeIndex")
    if warm_history is not None and not warm_history.columns.equals(z.columns):
        raise ValueError("warm_history must have the units (columns) of z")


@validated
def ticket_controller(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    saturation: Saturation,
    gain: PositiveFloat = 0.5,
    k0: float = 3.0,
    k_min: Annotated[float, Field(ge=0)] = 2.0,
    k_max: PositiveFloat = 8.0,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
    warm_history: pd.DataFrame | None = None,
) -> ControllerResult:
    """Run the label-free ticket-budget loop on a score matrix (module docstring); strictly causal.

    Parameters
        ----------
        z:
            time x unit score, LOWER = worse, NaN = no value (holds every state); sorted DatetimeIndex.
        budget:
            B, tickets per 100 unit-months (r* = B / (100 DAYS_PER_MONTH) openings per unit-day).
        saturation:
            "block" (L_fm), "deep" (L_dp) or "project" (L_pr, anti-windup).
        gain:
            rise of k per one month's worth of target tickets in excess (eta = gain / (r* N DAYS_PER_MONTH)).
        k0, k_min, k_max:
            cold-start cut (clipped into [k_min, k_max]), lower clamp, saturation level.
        n, off_delay:
            on-delay and off-delay in valid days.
        warm_history:
            score on history days (same units): k_0 = the smallest k in [k_min, k_max] whose fixed-k opening rate
            on it is <= r* (bisection, ``fleetmon`` warm start; ``k0`` if it has < ``WARM_MIN_DAYS`` defined days).
            The probe uses block semantics for every mode (with deep, slightly high: deep openings count).

    Returns
        -------
        ControllerResult (daily records, identity and bound terms in ``report``).
    """
    _check_scores(z, warm_history)
    if not k_min < k_max:
        raise ValueError("k_min must be < k_max")
    values = z.to_numpy(dtype=float)
    start = k0
    if warm_history is not None:
        start = _warm_k(warm_history.to_numpy(dtype=float), budget, k0, k_min, k_max, n, off_delay)
    trace: dict[str, np.ndarray] = {}
    alarms, ks, rep = _loop(
        values, budget, start, k_min, k_max, gain, n, off_delay,
        deep=saturation == "deep", project=saturation == "project", trace=trace,
    )  # fmt: skip
    r_star, eta = target_rate(budget), rep.eta
    daily = pd.DataFrame({"k": ks, **trace}, index=z.index)[_DAILY]
    charged = int(daily["charged"].sum())
    upper = float(daily["upper_clip"].sum())
    excess = charged - r_star * rep.exposure
    o_bar = float(np.maximum(daily["charged"] - r_star * daily["exposure"], 0).max()) if len(daily) else 0.0
    slack = (k_max - k_min) / eta
    report = ControllerReport(
        method="ticket_controller", saturation=saturation, budget=budget, r_star=r_star, k_min=k_min, k_max=k_max,
        k_start=rep.k_start, k_end=rep.k_end, n_open=charged + rep.n_deep, n_charged=charged, n_deep=rep.n_deep,
        exposure=rep.exposure, excess=excess, exceedances=int(daily["exceed"].sum()), eta=eta, gain=gain,
        lower_clip=rep.lower_clip, upper_clip=upper,
        identity_error=abs(excess - (rep.k_end - rep.k_start + upper - rep.lower_clip) / eta),
        max_daily_excess=o_bar,
        bound=slack + (upper / eta if saturation == "project" else o_bar),
        bound_a_priori=None if saturation == "project" else rep.bound, slack_months=(k_max - k_min) / gain,
        saturated_days=int((ks >= k_max).sum()),
    )  # fmt: skip
    a = _frame_like(alarms, z)
    return ControllerResult(alarms=a, daily=daily, tickets=tickets_from_alarms(a), report=report)


@validated
def window_margin(result: ControllerResult) -> float:
    """Return max over all windows W = [s, e] of (charged excess on W) - (Thm 1 bound on W); <= 0 if it holds.

    Bound on W: (k_max - k_min) / eta + o_e (block, deep; o_e = max_{t <= e} (O_t - r* N_t)+), or
    (k_max - k_min) / eta + sum_W c+_t / eta (project). O(T) via prefix sums.

    Parameters
        ----------
        result:
            a ``ticket_controller`` result.

    Returns
        -------
        float (<= 0 up to rounding when the bound holds on every window).
    """
    rep = result.report
    if rep.method != "ticket_controller" or rep.eta is None or rep.k_min is None or rep.k_max is None:
        raise ValueError("window_margin needs a ticket_controller result")
    d = result.daily
    x = (d["charged"] - rep.r_star * d["exposure"]).to_numpy()
    slack = (rep.k_max - rep.k_min) / rep.eta
    if rep.saturation == "project":
        x = x - d["upper_clip"].to_numpy() / rep.eta
        rhs = np.full(len(x), slack)
    else:
        rhs = slack + np.maximum.accumulate(np.maximum(x, 0.0))
    prefix = np.cumsum(x)
    best = prefix - np.minimum.accumulate(np.r_[0.0, prefix[:-1]])  # best window ending at each e
    return float((best - rhs).max()) if len(x) else 0.0


# ─── Open loop and online conformal baselines ─────────────────────────────────


type _Update = Callable[[int, int, float], float]
"""(exceedances, valid units, worst score -z of the day) -> next cut; called once per day."""


def _tickets(z: np.ndarray, k1: float, n: int, off_delay: int, update: _Update) -> tuple[np.ndarray, dict]:
    """The shared ticket logic with an externally chosen cut: on-delay n, off-delay, NaN hold, never blocked."""
    T, N = z.shape
    k = k1
    cnt = np.zeros(N, dtype=int)
    clear = np.zeros(N, dtype=int)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    rec = {key: np.zeros(T) for key in _DAILY}
    for t, row in enumerate(z):
        rec["k"][t] = k
        valid = ~np.isnan(row)
        cond = valid & (row < -k)
        cnt = np.where(valid, np.where(cond, cnt + 1, 0), cnt)
        clear = np.where(alarm & valid, np.where(cond, 0, clear + 1), clear)
        opened = ~alarm & (cnt >= n)
        alarm = (alarm & (clear < off_delay)) | opened
        clear = np.where(alarm, clear, 0)
        out[t] = alarm
        n_valid, n_exc = int(valid.sum()), int(cond.sum())
        rec["opened"][t] = rec["charged"][t] = int(opened.sum())
        rec["exceed"][t], rec["exposure"][t] = n_exc, n_valid
        k = update(n_exc, n_valid, float(-np.min(row[valid])) if n_valid else math.nan)
    return out, rec


def _baseline(
    method: str, z: pd.DataFrame, budget: float, out: np.ndarray, rec: dict, extras: dict | None = None, **fields
) -> ControllerResult:
    daily = pd.DataFrame(rec, index=z.index)[_DAILY]
    for key, values in (extras or {}).items():
        daily[key] = values
    r_star = target_rate(budget)
    charged, exposure = int(daily["charged"].sum()), float(daily["exposure"].sum())
    ks = daily["k"].to_numpy()
    report = ControllerReport(
        method=method, saturation=None, budget=budget, r_star=r_star, k_min=None, k_max=None,
        k_start=float(ks[0]) if len(ks) else math.nan, k_end=fields.pop("k_end"), n_open=charged,
        n_charged=charged, n_deep=0, exposure=exposure, excess=charged - r_star * exposure,
        exceedances=int(daily["exceed"].sum()), **fields,
    )  # fmt: skip
    a = _frame_like(out, z)
    return ControllerResult(alarms=a, daily=daily, tickets=tickets_from_alarms(a), report=report)


def _gaussian_cut(alpha: float) -> float:
    """Cut k with P(Z < -k) = alpha for Z ~ N(0, 1); +inf for alpha <= 0 (no exceedance), -inf for alpha >= 1."""
    if alpha <= 0:
        return math.inf
    if alpha >= 1:
        return -math.inf
    return float(-ndtri(alpha))


@validated
def gaussian_cut(budget: PositiveFloat) -> float:
    """Return the Gaussian nominal cut for a budget: k = -Phi^-1(r*) (E15 ``daily_z``'s label-free default).

    Parameters
        ----------
        budget:
            tickets per 100 unit-months.

    Returns
        -------
        float cut.
    """
    return _gaussian_cut(target_rate(budget))


@validated
def open_loop(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    cut: Literal["gaussian", "history"] | float = "gaussian",
    warm_history: pd.DataFrame | None = None,
    k_min: Annotated[float, Field(ge=0)] = 2.0,
    k_max: PositiveFloat = 8.0,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Fixed cut, no feedback, with the controller's ticket logic (no blocking).

    ``cut``: "gaussian" = ``gaussian_cut(budget)`` (nominal, assumes z ~ N(0, 1) per unit-day and ignores the
    on-delay); "history" = the controller's warm-start cut from ``warm_history`` (the smallest k in [k_min, k_max]
    whose fixed-k opening rate on the history is <= r*; the Gaussian cut if the history is too short), then held;
    a number = that cut (e.g. an original rule's default knob, ``FleetScore.default_cut``).

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        cut:
            the cut rule (above).
        warm_history:
            history scores, for cut = "history".
        k_min, k_max:
            bisection bracket of the history cut.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult (no bound: an open loop has no load guarantee).
    """
    _check_scores(z, warm_history)
    if cut == "gaussian":
        k = gaussian_cut(budget)
    elif cut == "history":
        if warm_history is None:
            raise ValueError('cut="history" needs warm_history')
        if not k_min < k_max:
            raise ValueError("k_min must be < k_max")
        k = _warm_k(warm_history.to_numpy(dtype=float), budget, gaussian_cut(budget), k_min, k_max, n, off_delay)
    else:
        k = float(cut)
    out, rec = _tickets(z.to_numpy(dtype=float), k, n, off_delay, lambda *_: k)
    return _baseline("open_loop", z, budget, out, rec, k_end=k)


@validated
def aci(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    gamma: PositiveFloat = ACI_GAMMA,
    target: OpenFraction | None = None,
    reference: Literal["gaussian", "history"] = "gaussian",
    warm_history: pd.DataFrame | None = None,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Adaptive conformal inference (Gibbs2021AdaptiveConformal) on the cut, with the controller's ticket logic.

    ACI keeps a working level alpha_t and the set C_t = {s <= Q(1 - alpha_t)} of the score s = -z; a unit-day
    is an error (exceedance) when z < -k_t, k_t = Q(1 - alpha_t). Update, once per day with N_t > 0 valid units
    (NaN-only days hold alpha):

        alpha_{t+1} = alpha_t + gamma (target - err_t),   err_t = #{i valid : z_t,i < -k_t} / N_t.

    Error used: the per-day POINT-level exceedance share of the fleet against ``target`` (default r*, the ticket
    target per unit-day, i.e. the same nominal level as ``gaussian_cut``). This is ACI as published: its quantity
    is miscoverage of single observations, and one shared cut per day makes the day's fleet share the natural
    error (the fleet average of the N_t unit-level errors, so one day is one ACI step). Its deterministic guarantee
    (Gibbs & Candes Prop. 4.1, which only needs err in [0, 1], err = 1 when alpha_t >= 1 and 0 when alpha_t <= 0)
    is |sum_t (err_t - target)| <= (max(alpha_1, 1 - alpha_1) + gamma) / gamma, in days. Since every opening needs
    n exceedance days not used by an earlier ticket, openings <= exceedances / n per unit: a point-level target r*
    over-delivers on the TICKET budget by design (it under-spends B); the event-level controller targets openings.

    Quantile Q: ``reference`` "gaussian" = standard normal (k = -Phi^-1(alpha_t)); "history" = empirical
    (inverted-cdf) quantile of the valid -z in ``warm_history`` (a fixed calibration pool). alpha_t <= 0 gives
    k = +inf (no exceedance), alpha_t >= 1 gives k = -inf (every valid unit exceeds). alpha_1 = target.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        gamma:
            ACI step size (0.005 in Gibbs & Candes' experiments).
        target:
            point-level target exceedance share; None = r*.
        reference, warm_history:
            the quantile function (above).
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "alpha" (the level used that day) and point_error / point_bound.
    """
    _check_scores(z, warm_history)
    level = target_rate(budget) if target is None else target
    if not 0 < level < 1:
        raise ValueError("the target level must be in (0, 1)")
    if reference == "history":
        if warm_history is None:
            raise ValueError('reference="history" needs warm_history')
        pool = -warm_history.to_numpy(dtype=float).ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        if not pool.size:
            raise ValueError("warm_history has no valid scores")

        def cut_of(a: float) -> float:
            if a <= 0:
                return math.inf
            if a >= 1:
                return -math.inf
            return float(np.quantile(pool, 1 - a, method="inverted_cdf"))
    else:
        cut_of = _gaussian_cut
    state = {"alpha": level, "error": 0.0}
    alphas: list[float] = []

    def update(n_exc: int, n_valid: int, _worst: float) -> float:
        alphas.append(state["alpha"])
        if n_valid:
            err = n_exc / n_valid
            state["error"] += err - level
            state["alpha"] += gamma * (level - err)
        return cut_of(state["alpha"])

    out, rec = _tickets(z.to_numpy(dtype=float), cut_of(level), n, off_delay, update)
    return _baseline(
        "aci", z, budget, out, rec, {"alpha": alphas}, k_end=cut_of(state["alpha"]), point_error=state["error"],
        point_bound=(max(level, 1 - level) + gamma) / gamma,
    )  # fmt: skip


@validated
def pid_csat(horizon: Annotated[int, Field(ge=3)], delta: OpenFraction = 0.01) -> float:
    """Return conformal PID's heuristic C_sat = (2 / pi) (ceil(log(T) delta) - 1 / log(T)) (their Appendix B).

    It puts the tan integrator's asymptote where a coverage gap of ``delta`` by time T = ``horizon`` forces a
    correction.

    Parameters
        ----------
        horizon:
            planned number of days T.
        delta:
            tolerated coverage gap.

    Returns
        -------
        float C_sat (> 0).
    """
    log_t = math.log(horizon)
    return 2 / math.pi * (math.ceil(log_t * delta) - 1 / log_t)


def _tan_integrator(x: float, t: int, k_i: float, c_sat: float) -> float:
    """r_t(x) = K_I tan(x log(t) / (t C_sat)); tan = sign(x) inf outside [-pi/2, pi/2] (conformal PID, after (4))."""
    if k_i == 0:
        return 0.0
    arg = x * math.log(t) / (t * c_sat)
    if abs(arg) > math.pi / 2:
        return math.copysign(math.inf, arg)
    return k_i * math.tan(arg)


@validated
def conformal_pid(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    lr: PositiveFloat | None = None,
    gain: PositiveFloat = 0.5,
    lr_window: PositiveInt | None = None,
    k_i: NonNegative = 1.0,
    c_sat: PositiveFloat | None = None,
    delta: OpenFraction = 0.01,
    k0: float | None = None,
    target: OpenFraction | None = None,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Conformal PID control (Angelopoulos2023ConformalPID): quantile tracking + tan integrator, scorecaster off.

    The tracked quantile is the cut, q_t = k_t on the score s = -z, so err_t = 1{s > q_t} = 1{z < -k_t}. Per day
    with N_t > 0 valid units (step counter t = 1, 2, ...; NaN-only days hold every state), err_t = the fleet's
    exceedance share (as ``aci``), and, as published (their eqs. (5), (7) and the tan integrator):

        k^P_{t+1} = k^P_t + eta_t (err_t - target)                       (quantile tracking, P)
        E_t       = sum_{i <= t} (err_i - target)
        k_{t+1}   = k^P_{t+1} + K_I tan(E_t log(t) / (t C_sat))           (error integration, I; tan = +-inf
                                                                           outside [-pi/2, pi/2])

    with k^P_1 = k_1 = ``k0`` (default ``gaussian_cut``). eta_t = ``lr`` (constant, their Prop. 1), or with
    ``lr_window`` = Delta their heuristic eta_t = lr * max{s over the last Delta update days} (B-hat_t; here the
    fleet's worst -z of each day, which outages make large). ``lr=None`` = gain / (target DAYS_PER_MONTH): a month
    at twice the target raises k^P by ``gain``, the same step as ``ticket_controller``. C_sat None = ``pid_csat``
    on the run's length with ``delta``; K_I = ``k_i`` (paper: a bound on the score scale; 0 = pure quantile
    tracking). No scorecaster (D term off).

    Difference from ``ticket_controller``: that loop is this quantile tracker on the cut with the error replaced by
    the EVENT-level count of ticket openings O_t - r* N_t (one per fault run, after the on-delay, latched by the
    off-delay) instead of the point-level exceedance share, with a fixed gain normalised by N, saturation /
    deep priority / projection on [k_min, k_max] instead of an unbounded quantile and a tan integrator, and a
    window load bound in tickets instead of long-run point coverage.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        lr, gain, lr_window:
            P step (above).
        k_i, c_sat, delta:
            tan integrator constants (above).
        k0:
            initial cut; None = gaussian_cut(budget).
        target:
            point-level target exceedance share; None = r*.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "k_p" and "k_i" (the P and I parts of the cut used that day) and point_error.
    """
    _check_scores(z, None)
    level = target_rate(budget) if target is None else target
    if not 0 < level < 1:
        raise ValueError("the target level must be in (0, 1)")
    step = gain / (level * DAYS_PER_MONTH) if lr is None else lr
    csat = pid_csat(max(len(z), 3), delta) if c_sat is None else c_sat
    start = gaussian_cut(budget) if k0 is None else k0
    state = {"p": start, "i": 0.0, "error": 0.0, "t": 0}
    worst: deque[float] = deque(maxlen=lr_window or 1)
    parts: dict[str, list[float]] = {"k_p": [], "k_i": []}

    def update(n_exc: int, n_valid: int, day_worst: float) -> float:
        parts["k_p"].append(state["p"])
        parts["k_i"].append(state["i"])
        if n_valid:
            state["t"] += 1
            err = n_exc / n_valid
            worst.append(day_worst)
            eta_t = step * max(worst) if lr_window else step
            state["p"] += eta_t * (err - level)
            state["error"] += err - level
            state["i"] = _tan_integrator(state["error"], int(state["t"]), k_i, csat)
        return state["p"] + state["i"]

    out, rec = _tickets(z.to_numpy(dtype=float), start, n, off_delay, update)
    return _baseline(
        "conformal_pid", z, budget, out, rec, parts, k_end=state["p"] + state["i"], point_error=state["error"]
    )


# ─── Plug-in statistics ───────────────────────────────────────────────────────


def _robust_daily_z(c: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional robust z of each day: (c - median) / (1.4826 MAD) across units (NaN if MAD = 0); E15's."""
    med = c.median(axis=1)
    dev = c.sub(med, axis=0)
    mad = MAD_TO_SIGMA * dev.abs().median(axis=1)
    return dev.div(mad.where(mad > 0), axis=0)


def _run_max(r: np.ndarray, width: int) -> np.ndarray:
    """Per unit: max of r over its last ``width`` valid values (NaN on invalid rows or before ``width`` values)."""
    out = np.full(r.shape, np.nan)
    for i in range(r.shape[1]):
        rows = np.flatnonzero(~np.isnan(r[:, i]))
        if len(rows) >= width:
            vals = pd.Series(r[rows, i]).rolling(width, min_periods=width).max().to_numpy()
            out[rows, i] = vals
    return out


def _rule_xy_score(r: pd.DataFrame) -> np.ndarray:
    values = r.to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.fmin(_run_max(values, RULE_XY_MINOR), _run_max(values, RULE_XY_MAJOR) / 2)


def _conformal_rank(stat: np.ndarray, window: int) -> np.ndarray:
    """z = Phi^-1(p), p = #{v in pool : v <= T_t,i} / |pool|, pool = all units' T over the last ``window`` rows."""
    out = np.full(stat.shape, np.nan)
    for t in range(len(stat)):
        pool = stat[max(0, t - window + 1) : t + 1].ravel()
        pool = np.sort(pool[~np.isnan(pool)])
        ok = ~np.isnan(stat[t])
        if pool.size and ok.any():
            out[t, ok] = ndtri(np.searchsorted(pool, stat[t, ok], side="right") / pool.size)
    return out


@validated
def fleet_score(
    X: pd.DataFrame,
    statistic: Statistic,
    history_end: pd.Timestamp | str,
    *,
    budget: PositiveFloat = 1.0,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
    window: PositiveInt = 30,
    smooth: PositiveInt = 7,
    fast_window: Annotated[int, Field(ge=14)] = 30,
) -> FleetScore:
    """Return a causal plug-in statistic as a score (lower = worse; a cut k alarms when score < -k).

    Each score at day t uses rows <= t and per-unit parameters from the history rows (before ``history_end``).
    The ticket logic (``open_loop``, ``ticket_controller``) with the cut ``default_cut``, on-delay ``n`` and
    off-delay ``off_delay`` reproduces the original rule's alarms:

    - ``daily_z`` (E15, experiments/daily_z_baselines.py): c = peer residual centred on the unit's history median;
      score = daily cross-sectional robust z (c - median_j c) / (1.4826 MAD_j c). Original: z < -k on n = 3 valid
      days, k = -Phi^-1(r*) (default_cut = ``gaussian_cut(budget)``); off-delay 1 (the alarm drops on the first
      valid clear day).
    - ``leloux`` (``peer.peers_leloux``): score = (r - m_i) / sigma_R,i with the history median m_i and the
      right-half RMS sigma_R,i; the original's q < m_i - k sigma_R,i is score < -k. Default k = 3, n = 3, off 1.
    - ``rule_xy`` (``peer.rule_xy``): score = min(M7, M3 / 2), M_y = max of r over the unit's last y valid days
      (counted from the start of each segment, history and monitored, as the original). minor (r < -x on 7 valid
      days) or major (r < -2x on 3) is exactly score < -x, so the cut IS the knob x (fraction of the peer median,
      not a z: choose k_min / k_max accordingly). Default x = 0.2, n = 1, off 1.
    - ``conformal_rank`` (``peer.conformal_peer``, restandardise off): T = trailing ``smooth``-day mean of the
      per-unit robust z, p = rank of T_t,i in the pool of all units' T over the last ``window`` days (fleet
      concurrent), score = Phi^-1(p). The original alarm p <= alpha is score < -k with k = -Phi^-1(alpha)
      except at p == alpha exactly (default_cut from alpha = r*(budget); n = 1, off 1). One more difference:
      where T is NaN the original shows no alarm, the score holds.
    - ``fast`` (``fleetmon`` fast channel): robust z of the one-step innovation of a rolling median + Huberised
      AR(1) per unit on c = r - history median (gate on). Original = ``fleet_monitor(channels=("fast",))``, i.e.
      ``ticket_controller(saturation="block")`` with ``warm_history`` (n = 3, off 7); default_cut = its k0 = 3.

    Parameters
        ----------
        X:
            fleet frame (``json_to_df`` layout): sorted DatetimeIndex x (feature, unit).
        statistic:
            one of ``STATISTICS``.
        history_end:
            first monitored day.
        budget:
            sets ``default_cut`` of daily_z and conformal_rank only.
        groups, feature, low_energy_gate:
            peer residual settings (``peer.peer_residuals``).
        window, smooth:
            conformal_rank's pool days and trailing-mean days.
        fast_window:
            fast channel's rolling-median window (valid days).

    Returns
        -------
        FleetScore (history and monitored scores, the original rule's cut and delays).
    """
    if not isinstance(X.index, pd.DatetimeIndex) or not X.index.is_monotonic_increasing:
        raise ValueError("X.index must be a sorted DatetimeIndex")
    end = pd.Timestamp(history_end)
    if X.index.tz is not None and end.tzinfo is None:
        end = end.tz_localize(X.index.tz)
    H = int((X.index < end).sum())
    if not 0 < H < len(X):
        raise ValueError("history_end must leave history and monitored rows")
    hist, mon = X.iloc[:H], X.iloc[H:]
    n, off, cut = 1, 1, 0.0
    if statistic == "daily_z":
        r_hist, r_mon = _residuals(hist, mon, feature, groups, low_energy_gate, True)
        score = _robust_daily_z(pd.concat([r_hist, r_mon])).to_numpy()
        n, cut = 3, gaussian_cut(budget)
    elif statistic == "leloux":
        r_hist, r_mon = _residuals(hist, mon, feature, groups, low_energy_gate)
        centre = r_hist.median()
        above = r_hist.sub(centre).where(r_hist.gt(centre))
        sigma_right = np.sqrt((above**2).mean()).fillna(0).clip(lower=_EPS)
        score = pd.concat([r_hist, r_mon]).sub(centre).div(sigma_right).to_numpy()
        n, cut = 3, 3.0
    elif statistic == "rule_xy":
        r_hist, r_mon = _residuals(hist, mon, feature, groups, low_energy_gate)
        score = np.vstack([_rule_xy_score(r_hist), _rule_xy_score(r_mon)])
        cut = 0.2
    elif statistic == "conformal_rank":
        r_hist, r_mon = _residuals(hist, mon, feature, groups, low_energy_gate, True)
        r = pd.concat([r_hist, r_mon])
        stat = (r / _robust_sigma(r_hist)).rolling(smooth, min_periods=max(1, smooth // 2)).mean()
        score = _conformal_rank(stat.to_numpy(), window)
        r_hist = r
        cut = gaussian_cut(budget)
    else:
        from anomalydetection.fleetmon import _channel_stats  # fleetmon imports this module: import here

        r = peer_residuals(X, feature, groups, low_energy_gate)
        c = r - r.iloc[:H].median()
        score = _channel_stats(c, H, ("fast",), fast_window, 30)["fast"]
        n, off, cut = 3, 7, 3.0
    units = X.xs(feature, level=0, axis=1).columns
    frame = pd.DataFrame(score, index=X.index, columns=units)
    return FleetScore(
        statistic=statistic, history=frame.iloc[:H], monitor=frame.iloc[H:], default_cut=cut, n=n, off_delay=off
    )
