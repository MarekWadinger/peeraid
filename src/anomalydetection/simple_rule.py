"""A simple fleet rule with an adaptive, protected baseline and two fixed rules in physical units (EXPLORATORY).

Idea: "adaptive model, fixed rule". No alarm budget, no calibration: the rule's two thresholds are fractions of the
peer level (a 5 % persistent loss, a 50 % outage), the adaptive part only removes each unit's own static offset.

Per unit i and valid day t (``peer_residuals`` with the low-energy gate; NaN days hold all state):

1. d_t = y_t / median_peers_t - 1, the peer residual.
2. b_t = median of the unit's valid d over its last ``W`` valid days **on which it had no open alarm** (the baseline is
   frozen while alarmed, so an alarmed fault cannot teach itself away). Warm-up: the first ``W`` valid days of the
   history; no alarm opens in them. A history with fewer than ``W`` valid days is all warm-up and the baseline uses the
   days it has (at least ``n``).
3. x_t = d_t - b_t.
4. OUTAGE opens an episode if x_t < -``d_big`` on any valid day; PERSISTENT if the median of x over the last ``n`` valid
   days is < -``d_small``.
5. The episode closes when that n-day median is >= -``d_small`` / 2 and x_t >= -``d_big``.

The rule that opened each episode is recorded (``simple_rule_episodes``). The alarm is causal: day t uses days <= t.
"""

import warnings

import numpy as np
import pandas as pd
from pydantic import PositiveFloat, PositiveInt

from anomalydetection._validation import validated
from anomalydetection.peer import Groups, peer_residuals

RULE_NONE, RULE_OUTAGE, RULE_PERSISTENT = 0, 1, 2
RULE_NAMES = {RULE_OUTAGE: "outage", RULE_PERSISTENT: "persistent"}


def _median_cols(buf: np.ndarray, cols: np.ndarray, count: np.ndarray, need: int) -> np.ndarray:
    """Median over axis 0 of ``buf[:, cols]`` ignoring NaN; NaN where fewer than ``need`` values."""
    out = np.full(len(cols), np.nan)
    if not len(cols):
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(buf[:, cols], axis=0)
    ok = count[cols] >= need
    out[ok] = med[ok]
    return out


def _simulate(
    r: np.ndarray, n_hist: int, window: int, d_big: float, d_small: float, n: int, freeze: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the rule on a residual matrix (days x units). Returns (alarm, rule opened, x, baseline), all days x units."""
    n_days, n_units = r.shape
    alarm = np.zeros((n_days, n_units), dtype=bool)
    opened = np.zeros((n_days, n_units), dtype=np.int8)
    x_out = np.full((n_days, n_units), np.nan)
    b_out = np.full((n_days, n_units), np.nan)
    state = np.zeros(n_units, dtype=bool)
    buf = np.full((window, n_units), np.nan)
    b_count = np.zeros(n_units, dtype=int)
    b_ptr = np.zeros(n_units, dtype=int)
    xbuf = np.full((n, n_units), np.nan)
    x_count = np.zeros(n_units, dtype=int)
    x_ptr = np.zeros(n_units, dtype=int)
    seen = np.zeros(n_units, dtype=int)
    for t in range(n_days):
        d = r[t]
        valid = ~np.isnan(d)
        if not valid.any():
            alarm[t] = state
            continue
        vi = np.flatnonzero(valid)
        seen[vi] += 1
        b = np.full(n_units, np.nan)
        b[vi] = _median_cols(buf, vi, b_count, n)
        x = d - b
        xv = ~np.isnan(x)
        xi = np.flatnonzero(xv)
        xbuf[x_ptr[xi], xi] = x[xi]
        x_ptr[xi] = (x_ptr[xi] + 1) % n
        x_count[xi] = np.minimum(x_count[xi] + 1, n)
        xmed = np.full(n_units, np.nan)
        xmed[xi] = _median_cols(xbuf, xi, x_count, n)
        enabled = (seen > window) | (t >= n_hist)
        with np.errstate(invalid="ignore"):
            outage = xv & (x < -d_big) & enabled & ~state
            persistent = ~np.isnan(xmed) & (xmed < -d_small) & enabled & ~state
            close = state & xv & ~np.isnan(xmed) & (xmed >= -d_small / 2) & (x >= -d_big)
        opened[t, persistent & ~outage] = RULE_PERSISTENT
        opened[t, outage] = RULE_OUTAGE
        state = (state | outage | persistent) & ~close
        alarm[t] = state
        learn = np.flatnonzero(valid & ~state) if freeze else vi
        buf[b_ptr[learn], learn] = d[learn]
        b_ptr[learn] = (b_ptr[learn] + 1) % window
        b_count[learn] = np.minimum(b_count[learn] + 1, window)
        x_out[t], b_out[t] = x, b
    return alarm, opened, x_out, b_out


def _prepare(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame | None, d_big: float, d_small: float, groups: Groups, feature: str
) -> tuple[pd.DataFrame, int]:
    if d_small >= d_big:
        raise ValueError("d_small must be smaller than d_big")
    if X_monitor is not None and len(X_monitor) and len(X_history) and X_monitor.index[0] <= X_history.index[-1]:
        raise ValueError("X_monitor must start after the last day of X_history")
    full = X_history if X_monitor is None else pd.concat([X_history, X_monitor])
    return peer_residuals(full, feature, groups, True), len(X_history)


@validated
def simple_rule(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    window: PositiveInt = 90,
    d_big: PositiveFloat = 0.5,
    d_small: PositiveFloat = 0.05,
    n: PositiveInt = 7,
    groups: Groups = "string",
    feature: str = "Values",
) -> pd.DataFrame:
    """Alarm days of the simple fleet rule (adaptive protected baseline, fixed outage and persistent rules).

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames, time x (feature, unit); the monitored days follow the history. With ``X_monitor=None`` the
            rule runs on the history itself.
        window:
            W, valid not-alarmed days of the baseline median (default 90).
        d_big:
            outage cut, fraction of the peer level lost on one day (default 0.5).
        d_small:
            persistent cut, fraction of the peer level lost as the n-day median (default 0.05).
        n:
            length of the persistent rule in valid days (default 7).
        groups, feature:
            residual options (``peer_residuals``; the low-energy gate is always on).

    Returns
        -------
        pd.DataFrame, time x unit, bool, on the monitored index (the history index if ``X_monitor`` is None). An alarm
        state is held on NaN days; a day is True while an episode is open.
    """
    r, n_hist = _prepare(X_history, X_monitor, d_big, d_small, groups, feature)
    alarm, _, _, _ = _simulate(r.to_numpy(dtype=float), n_hist, window, d_big, d_small, n)
    frame = pd.DataFrame(alarm, index=r.index, columns=r.columns)
    return frame if X_monitor is None else frame.iloc[n_hist:]


@validated
def simple_rule_episodes(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    window: PositiveInt = 90,
    d_big: PositiveFloat = 0.5,
    d_small: PositiveFloat = 0.05,
    n: PositiveInt = 7,
    groups: Groups = "string",
    feature: str = "Values",
) -> pd.DataFrame:
    """Alarm episodes of ``simple_rule`` with the rule that opened each (history episodes included).

    Returns
        -------
        pd.DataFrame with columns unit, open, close (first day with the alarm off; NaT while still open at the end of
        the data), rule ("outage" or "persistent"), x_open (x on the opening day).
    """
    r, n_hist = _prepare(X_history, X_monitor, d_big, d_small, groups, feature)
    alarm, opened, x, _ = _simulate(r.to_numpy(dtype=float), n_hist, window, d_big, d_small, n)
    rows = []
    index = r.index
    for j, unit in enumerate(r.columns):
        starts = np.flatnonzero(opened[:, j] > 0)
        for s in starts:
            off = np.flatnonzero(~alarm[s:, j])
            close = index[s + off[0]] if len(off) else pd.NaT
            rows.append((unit, index[s], close, RULE_NAMES[int(opened[s, j])], float(x[s, j])))
    return pd.DataFrame(rows, columns=["unit", "open", "close", "rule", "x_open"])


@validated
def ramp_masking_bound(d_small: PositiveFloat = 0.05, window: PositiveInt = 90) -> float:
    """Slowest ramp (fraction of the peer level per day) the persistent rule opens on without noise.

    A linear loss of slope s makes a rolling-window baseline lag by (W + 1) / 2 days, so x tends to -s (W + 1) / 2 and
    the rule opens iff s > s_star = 2 d_small / (W + 1) (``research/theory_adaptive_rule.md``: 2k / (w + 1)).
    """
    return 2.0 * d_small / (window + 1)
