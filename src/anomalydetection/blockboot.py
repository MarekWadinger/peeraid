"""Two-way (unit x calendar-month) block bootstrap for fleet recall and rate estimates, and Holm's step-down.

Units of one fleet share fleet-wide days, and one unit's events share its own history, so neither units nor months are
independent. The two-way ("pigeonhole") bootstrap resamples units with replacement and calendar months with
replacement, independently, and gives an observation in cell (unit u, month t) the weight ``a_u x b_t`` (the
multiplicities of u and t in the draw). Strata keep the sizes fixed: units are resampled within a stratum (a fleet; one
stratum for the physical units that two data windows share), months within a fleet. The statistic is a ratio
``sum(w num) / sum(w den)``: recall (``den`` = 1 per episode, ``num`` = detected) or a rate (``den`` = unit-years of the
cell). All methods and comparisons of one analysis use the same draws, so paired differences are paired.

The pigeonhole scheme is known to be slightly conservative in the variance; intervals are percentile intervals.
"""

import numpy as np
from pydantic import PositiveInt

from anomalydetection._validation import validated


@validated
def stratified_counts(strata: np.ndarray, n_boot: PositiveInt, seed: int = 0) -> np.ndarray:
    """Bootstrap multiplicities of blocks resampled with replacement within strata.

    Parameters
        ----------
        strata:
            integer stratum label of every block (length = number of blocks).
        n_boot:
            number of resamples.
        seed:
            seed of the generator.

    Returns
        -------
        np.ndarray, float, shape (n_boot, n_blocks): how often each block is drawn; every stratum of size s sums to s.
    """
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(strata)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    return out


@validated
def two_way_ratio(
    num: np.ndarray,
    den: np.ndarray,
    unit: np.ndarray,
    month: np.ndarray,
    unit_counts: np.ndarray,
    month_counts: np.ndarray,
    chunk: PositiveInt = 200,
) -> np.ndarray:
    """Weighted ratio ``sum(w num) / sum(w den)`` per draw, with ``w = unit_counts[:, unit] * month_counts[:, month]``.

    Parameters
        ----------
        num:
            observations x K numerators (K statistics evaluated on the same draws, e.g. several methods).
        den:
            observations denominators.
        unit, month:
            integer block code of every observation (indices into the columns of the counts).
        unit_counts, month_counts:
            multiplicities from ``stratified_counts`` (same number of draws).
        chunk:
            draws processed at once (memory).

    Returns
        -------
        np.ndarray, shape (n_boot, K); NaN where a draw has zero total denominator.
    """
    num = np.asarray(num, dtype=float)
    if num.ndim == 1:
        num = num[:, None]
    den = np.asarray(den, dtype=float)
    n_boot = unit_counts.shape[0]
    if month_counts.shape[0] != n_boot:
        raise ValueError("unit_counts and month_counts need the same number of draws")
    out = np.empty((n_boot, num.shape[1]))
    for lo in range(0, n_boot, chunk):
        hi = min(lo + chunk, n_boot)
        w = unit_counts[lo:hi][:, unit] * month_counts[lo:hi][:, month]
        d = w @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo:hi] = (w @ num) / d[:, None]
    return out


@validated
def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws (NaN draws ignored).

    Parameters
        ----------
        draws:
            bootstrap replicates of one statistic.
        level:
            coverage, default 0.95.

    Returns
        -------
        (lower, upper).
    """
    lo, hi = np.nanpercentile(draws, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


@validated
def bootstrap_p(draws: np.ndarray, null: float = 0.0) -> float:
    """Two-sided percentile bootstrap p-value of ``null``: ``2 min(P(d <= null), P(d >= null))``, floored at 1 / B.

    Parameters
        ----------
        draws:
            bootstrap replicates of a difference.
        null:
            hypothesised value.

    Returns
        -------
        float in [1 / B, 1].
    """
    d = np.asarray(draws, dtype=float)
    d = d[~np.isnan(d)]
    p = 2 * min(float((d <= null).mean()), float((d >= null).mean()))
    return float(min(1.0, max(p, 1.0 / len(d))))


@validated
def holm(p: np.ndarray) -> np.ndarray:
    """Holm's step-down adjusted p-values (family-wise error control), in the input order.

    Parameters
        ----------
        p:
            raw p-values.

    Returns
        -------
        np.ndarray of adjusted p-values, each at most 1.
    """
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[order] = adj
    return out
