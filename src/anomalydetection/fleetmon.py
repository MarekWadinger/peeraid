"""Fleet monitor v2: three fleet-standardised channels per unit, saturating rate loops, escalation (SPEC8).

Input: the peer residual r (``peer.peer_residuals``, low-energy gate on by default), centred on each unit's history
median: c_t,i = r_t,i - median_hist r_i. History = rows before ``history_end``; the loops run on the rest.

Channels (time x unit; each is a daily cross-sectional robust z over the fleet, low = deficit, NaN = no value):

- ``fast``: one-step innovation of a per-unit rolling median of the last ``fast_window`` valid days of c plus a
  clipped (Huberised) online AR(1) term (numpy port of a removed experiment's ``rq30arc_np``: warm-up 14 valid days,
  scale 1.4826 x rolling median |innovation|, floored at ``peer.SCALE_FLOOR`` x the day's fleet median scale,
  AR moments with a 30-day half-life, deviation clipped at +-2 scales, phi in [0, 0.95]). Steps, outages.
- slow level s_t,i = trailing median over ``slow_window`` calendar days of the fleet-relative residual
  c_t,i - median_j c_t,j (the daily centring makes any common additive drift cancel exactly, before the median).
- ``yoy``: s_t,i - s_{t-365,i} (same calendar date one year back; NaN until a year exists). Forgets after a year.
- ``anchor``: s_t,i - median_hist s_i (frozen reference). Never forgets: slow ramps, degradation.

Every channel is set to NaN where c is NaN, so a missing / gated day holds every loop's state.

Loops (``controller._loop``, imported here unchanged): the saturating integral loop of ``ratecontrol.rate_control``
(same update law, k_max explicit) with an off-delay: per loop with budget B_c and r* = B_c / (100 DAYS_PER_MONTH),

    k_{t+1} = max(k_min, k_t + eta (O_t - r* N_t)),  eta = gain / (r* N DAYS_PER_MONTH),

O_t = openings on day t (no opening while k_t >= k_max), N_t = units with a valid statistic. A ticket opens after
``n`` consecutive valid days with z < -k_t and closes after ``off_delay`` consecutive valid days with z >= -k_t.
Telescoping gives, for every window [s, t], sum (O_u - r* N_u) <= (k_{t+1} - k_s) / eta <= (k_max - k_min) / eta + N
(``LoopReport.bound``). Warm start: k_0 = the smallest k in [k_min, k_max] whose fixed-k opening rate on the
history is <= r* (bisection), when the channel has at least ``WARM_MIN_DAYS`` defined history days; else ``k0``.

Deep priority (``deep_priority=True``, rule L_dp of the fleet monitor theorem note, removed, see commit f3ab13d):
a ticket also opens after ``n`` consecutive valid days with z < -k_max whatever k_t is; such an opening is not fed
back (``LoopReport.n_deep``), and tickets release at -min(k_t, k_max). Detection of a deficit below -k_max is then
unconditional; the load bound gains the number of deep runs, which depends on the z path only.

Schemes: ``split`` = one loop per channel with budget w_c B (w_c = 0: channel off); ``merge`` = one loop with B on a
merged z: ``evalue`` (p_c = Phi(z_c), calibrated e_c = kappa p_c^(kappa - 1), weighted average over the channels
defined that day, back to z = Phi^-1(min(1/2, 1/e))) or ``min`` (Bonferroni: z = Phi^-1(min(1/2, C Phi(min_c z_c))),
C = channels defined that day).

Escalation, not dedup: a ticket is per (unit, channel); an open ticket of one channel never blocks another channel's
opening. ``work_items`` merges them for the operator: one item per maximal run of days on which any channel alarms.
"""

import warnings
from collections import deque
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from scipy.special import ndtr, ndtri

from anomalydetection._validation import validated
from anomalydetection.controller import WARM_MIN_DAYS as WARM_MIN_DAYS  # re-exported
from anomalydetection.controller import LoopReport, _loop, _warm_k
from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.episodes import DAYS_PER_MONTH as DAYS_PER_MONTH  # re-exported
from anomalydetection.episodes import TICKET_COLUMNS, tickets_from_alarms
from anomalydetection.peer import SCALE_FLOOR, Groups, peer_residuals

type Channel = Literal["fast", "yoy", "anchor"]

CHANNELS: tuple[Channel, ...] = ("fast", "yoy", "anchor")
FAST_WARMUP = 14
"""Valid days before the fast layer emits innovations (level and scale initialised from them)."""
AR_HALF_LIFE = 30.0
AR_CLIP = 2.0
YEAR_DAYS = 365
MIN_UNITS = 3
"""Units with a valid value needed for a day's cross-sectional robust z."""
MERGED = "merged"

_EPS = 1e-300


class FleetMonitorResult(BaseModel):
    """Monitored-days output of ``fleet_monitor``; loop names are the channels (split) or ``MERGED`` (merge)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    stats: dict[str, pd.DataFrame]
    """Channel z (time x unit, monitored days; plus ``MERGED`` under scheme merge)."""
    alarms: dict[str, pd.DataFrame]
    """Per loop: open-ticket state, time x unit bool."""
    k: pd.DataFrame
    """Cut k_t used on each monitored day, time x loop."""
    loops: dict[str, LoopReport]
    tickets: pd.DataFrame
    """``TICKET_COLUMNS`` + ``channel``: one row per (unit, loop) ticket."""
    work_items: pd.DataFrame
    """``TICKET_COLUMNS`` + ``channels`` (comma-joined loops whose tickets overlap the item): operator view."""


# ─── Channels ─────────────────────────────────────────────────────────────────


def _nanmedian(x: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN
        return np.nanmedian(x, axis=axis, keepdims=keepdims)


def _robust_z(x: np.ndarray) -> np.ndarray:
    """Daily cross-sectional robust z (row-wise); NaN on days with < MIN_UNITS values or zero MAD."""
    med = _nanmedian(x, 1, keepdims=True)
    mad = MAD_TO_SIGMA * _nanmedian(np.abs(x - med), 1, keepdims=True)
    ok = (np.sum(~np.isnan(x), axis=1, keepdims=True) >= MIN_UNITS) & (mad > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, (x - med) / np.where(ok, mad, 1.0), np.nan)


def _innovations(c: np.ndarray, window: int) -> np.ndarray:
    """Fast layer: one-step innovation of rolling median + clipped AR(1) per unit (NaN = no data, state held)."""
    T, N = c.shape
    a = 1.0 - 2.0 ** (-1.0 / AR_HALF_LIFE)
    e = np.full((T, N), np.nan)
    vals = [deque(maxlen=window) for _ in range(N)]
    absd = [deque(maxlen=window) for _ in range(N)]
    seen = np.zeros(N, dtype=int)
    dprev = np.full(N, np.nan)
    sxy = np.zeros(N)
    sxx = np.zeros(N)
    for t in range(T):
        scale = np.array([MAD_TO_SIGMA * np.median(absd[i]) if seen[i] >= FAST_WARMUP else np.nan for i in range(N)])
        pos = scale[np.isfinite(scale) & (scale > 0)]
        floor = SCALE_FLOOR * float(np.median(pos)) if pos.size else 0.0
        for i in map(int, np.flatnonzero(~np.isnan(c[t]))):
            x = float(c[t, i])
            seen[i] += 1
            if seen[i] <= FAST_WARMUP:
                vals[i].append(x)
                if seen[i] == FAST_WARMUP:
                    level = float(np.median(vals[i]))
                    absd[i].extend(abs(v - level) for v in vals[i])
                continue
            base = float(np.median(vals[i]))
            pred = base + float(np.clip(sxy[i] / sxx[i], 0.0, 0.95)) * dprev[i] if sxx[i] > 0 else base
            s = max(float(scale[i]), floor, 1e-12)
            e[t, i] = (x - pred) / s
            dv = float(np.clip(x - base, -AR_CLIP * s, AR_CLIP * s))
            if np.isfinite(dprev[i]):
                sxy[i] = (1 - a) * sxy[i] + a * dv * dprev[i]
                sxx[i] = (1 - a) * sxx[i] + a * dprev[i] ** 2
            dprev[i] = dv
            absd[i].append(abs(x - pred))
            vals[i].append(x)
    return e


def _year_back(index: pd.DatetimeIndex) -> np.ndarray:
    """Row of the same calendar date 365 days earlier, -1 where the index has no such row."""
    day = index.tz_localize(None).to_numpy().astype("datetime64[D]")  # local calendar dates
    target = day - np.timedelta64(YEAR_DAYS, "D")
    pos = np.minimum(np.searchsorted(day, target), len(day) - 1)
    return np.where(day[pos] == target, pos, -1)


def _channel_stats(
    c: pd.DataFrame, H: int, channels: tuple[Channel, ...], fast_window: int, slow_window: int
) -> dict[str, np.ndarray]:
    """Channel z on all rows of the centred residual ``c`` (time x unit, DatetimeIndex); H = history rows."""
    values = c.to_numpy(dtype=float)
    missing = np.isnan(values)
    out: dict[str, np.ndarray] = {}
    if "fast" in channels:
        out["fast"] = _robust_z(_innovations(values, fast_window))
    if {"yoy", "anchor"} & set(channels):
        rel = c.sub(_nanmedian(values, 1), axis=0)
        level = rel.rolling(f"{slow_window}D", min_periods=max(3, slow_window // 3)).median().to_numpy()
        s = np.where(missing, np.nan, level)
        if "yoy" in channels:
            back = _year_back(pd.DatetimeIndex(c.index))
            prev = np.where((back >= 0)[:, None], s[np.maximum(back, 0)], np.nan)
            out["yoy"] = _robust_z(s - prev)
        if "anchor" in channels:
            out["anchor"] = _robust_z(s - _nanmedian(s[:H], 0))
    return {ch: np.where(missing, np.nan, out[ch]) for ch in channels}


def _merge(stats: dict[str, np.ndarray], weights: dict[str, float], how: str, kappa: float) -> np.ndarray:
    """Merged z (low = evidence) of the channel z's; NaN where no channel is defined."""
    z = np.stack(list(stats.values()))
    ok = ~np.isnan(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        if how == "min":
            n_def = ok.sum(axis=0)
            p = n_def * ndtr(np.where(ok, z, np.inf).min(axis=0))
        else:
            w = np.array([weights[ch] for ch in stats])[:, None, None] * ok
            e = kappa * np.clip(ndtr(np.where(ok, z, 0.0)), _EPS, 1.0) ** (kappa - 1)
            p = w.sum(axis=0) / (w * e).sum(axis=0)
        return np.where(ok.any(axis=0), ndtri(np.clip(p, _EPS, 0.5)), np.nan)


def _work_items(alarms: dict[str, pd.DataFrame], tickets: pd.DataFrame) -> pd.DataFrame:
    any_alarm = np.logical_or.reduce([a.to_numpy() for a in alarms.values()])
    first = next(iter(alarms.values()))
    items = tickets_from_alarms(pd.DataFrame(any_alarm, index=first.index, columns=first.columns))
    channels = []
    for unit, lo, hi in items.itertuples(index=False):
        mine = tickets[(tickets["unit"] == unit) & (tickets["open"] <= hi) & (tickets["close"] >= lo)]
        channels.append(",".join(sorted(set(mine["channel"]))))
    return items.assign(channels=channels)


# ─── Public API ───────────────────────────────────────────────────────────────


@validated
def fleet_monitor(
    X: pd.DataFrame,
    history_end: pd.Timestamp | str,
    budget: PositiveFloat,
    channels: Annotated[tuple[Channel, ...], Field(min_length=1)] = CHANNELS,
    scheme: Literal["split", "merge"] = "split",
    split: tuple[Annotated[float, Field(ge=0)], ...] | None = None,
    merge: Literal["evalue", "min"] = "evalue",
    kappa: Annotated[float, Field(gt=0, lt=1)] = 0.5,
    k_max: PositiveFloat = 8.0,
    k_min: Annotated[float, Field(ge=0)] = 2.0,
    k0: float = 3.0,
    gain: PositiveFloat = 0.5,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
    warm: bool = True,
    deep_priority: bool = False,
    fast_window: Annotated[int, Field(ge=FAST_WARMUP)] = 30,
    slow_window: Annotated[int, Field(ge=3)] = 30,
    groups: Groups = "string",
    feature: str = "Values",
    low_energy_gate: bool = True,
) -> FleetMonitorResult:
    """Run the fleet monitor on a fleet frame; strictly causal (day t uses rows <= t and the history only).

    Parameters
        ----------
        X:
            fleet frame, sorted DatetimeIndex x (feature, unit); history and monitored days together.
        history_end:
            first monitored day: rows before it are the history (reference levels, warm start), the rest is scored.
        budget:
            B, total tickets per 100 unit-months over all loops (split: B_c = w_c B; merge: one loop with B).
        channels, scheme, split, merge, kappa:
            active channels; ``split`` = per-channel loops with weights ``split`` (one per channel, sum 1; default
            equal); ``merge`` = one loop on the ``merge`` statistic (``evalue`` weights = ``split``, calibrator
            exponent ``kappa``).
        k_max, k_min, k0, gain:
            opening block, lower clamp, cold-start cut and loop gain (rise of k per month of excess target tickets).
        n, off_delay:
            on-delay and off-delay in valid days.
        warm:
            warm-start each loop's k from the history (see module docstring).
        deep_priority:
            unbudgeted openings below -k_max whatever k (rule L_dp, module docstring).
        fast_window, slow_window:
            fast rolling-median window (valid days); slow-level window (calendar days).
        groups, feature, low_energy_gate:
            peer residual settings (``peer.peer_residuals``).

    Returns
        -------
        FleetMonitorResult on the monitored days.
    """
    if not isinstance(X.index, pd.DatetimeIndex) or not X.index.is_monotonic_increasing:
        raise ValueError("X.index must be a sorted DatetimeIndex")
    if len(set(channels)) != len(channels):
        raise ValueError("channels must be distinct")
    if not k_min < k_max:
        raise ValueError("k_min must be < k_max")
    weights = np.full(len(channels), 1 / len(channels)) if split is None else np.asarray(split, dtype=float)
    if len(weights) != len(channels) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("split needs one weight per channel, summing to 1")
    end = pd.Timestamp(history_end)
    if X.index.tz is not None and end.tzinfo is None:
        end = end.tz_localize(X.index.tz)  # a naive date on a tz-aware index means the index's local date
    H = int((X.index < end).sum())
    if not 0 < H < len(X):
        raise ValueError("history_end must leave history and monitored rows")

    r = peer_residuals(X, feature, groups, low_energy_gate)
    c = r - r.iloc[:H].median()
    stats = _channel_stats(c, H, channels, fast_window, slow_window)
    w: dict[str, float] = dict(zip(channels, weights.tolist(), strict=True))
    if scheme == "merge":
        stats[MERGED] = _merge(stats, w, merge, kappa)
        plan = {MERGED: budget}
    else:
        plan = {ch: w[ch] * budget for ch in channels if w[ch] > 0}

    mon = X.index[H:]
    units = c.columns
    alarms, ks, loops, tables = {}, {}, {}, []
    for name, b in plan.items():
        z = stats[name]
        start = _warm_k(z[:H], b, k0, k_min, k_max, n, off_delay) if warm else k0
        a, k_series, loops[name] = _loop(z[H:], b, start, k_min, k_max, gain, n, off_delay, deep=deep_priority)
        alarms[name] = pd.DataFrame(a, index=mon, columns=units)
        ks[name] = k_series
        tables.append(tickets_from_alarms(alarms[name]).assign(channel=name))
    tickets = pd.concat(tables, ignore_index=True).sort_values(["unit", "open", "channel"], ignore_index=True)
    return FleetMonitorResult(
        stats={name: pd.DataFrame(v[H:], index=mon, columns=units) for name, v in stats.items()},
        alarms=alarms,
        k=pd.DataFrame(ks, index=mon),
        loops=loops,
        tickets=tickets[[*TICKET_COLUMNS, "channel"]],
        work_items=_work_items(alarms, tickets),
    )
