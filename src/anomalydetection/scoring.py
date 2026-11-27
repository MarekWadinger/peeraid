"""The two scoring tools of the benchmark: the per-test to per-unit-time conversion and the Poisson oracle ceiling.

Both are used as scoring tools only, never as methods. They are classical results (waiting times of runs and of
delay timers, see Xu et al. 2012 for delay timers; the Poisson count law); what is ours is the use: the rate target
in false openings per unit-year and the two-sided band around it.

Conversion (renewal formula). A unit is tested once per test period. A test exceeds with probability ``alpha``
(i.i.d. under the null). An alarm opens after ``n`` consecutive exceedances and closes after ``m`` consecutive
non-exceedances (``m = 0``: no off-delay, each run of ``n`` exceedances is an opening and ``n = 1`` is the plain
per-test alarm). One opening per renewal cycle, so with the expected waiting times

    T_n = (1 - alpha^n) / ((1 - alpha) alpha^n)          (n successes in a row, success probability alpha),
    W_m = (1 - q^m) / (alpha q^m),   q = 1 - alpha        (m failures in a row),

the openings per test are ``lambda = 1 / (T_n + W_m)``. For ``n = 1, m = 0`` this is ``alpha`` itself, so a per-test
level of 0.01 on daily tests is 3.65 openings per unit-year. The i.i.d. assumption is the one limit: dependent scores
open less often per exceedance and the formula says nothing about that.

Oracle ceiling. A perfectly calibrated i.i.d. method opens false alarms as Poisson(eps x unit-years). The probability
that it lands in the two-sided band [0.5, 1.2] x eps (the band is ours, not the field's criterion) or under the ceiling
eps (the field's one-sided form) is the most a label-based check can credit any method in that cell.
"""

import math
from typing import Annotated

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt
from scipy import stats
from scipy.optimize import brentq

from anomalydetection._validation import validated

DAYS_PER_YEAR = 365.25
BAND = (0.5, 1.2)
"""Two-sided band around the target rate (ours)."""
UNRESOLVABLE_EXPECTED = 6.0
"""Expected false alarms below which a cell is called unresolvable (ours).

Source: sec. 12.2 of the controller theory note, removed, see commit 6d229be.
"""

Level = Annotated[float, Field(gt=0, lt=1)]
NonNegInt = Annotated[int, Field(ge=0)]


@validated
def opening_rate(alpha: Level, n: PositiveInt, m: NonNegInt = 0) -> float:
    """Openings per test of the n-on / m-off rule under i.i.d. exceedance probability ``alpha`` (renewal formula).

    Parameters
        ----------
        alpha:
            per-test exceedance probability, in (0, 1).
        n:
            consecutive exceedances that open an alarm.
        m:
            consecutive non-exceedances that close it (0 = no off-delay).

    Returns
        -------
        float, expected openings per test; ``alpha`` for ``n = 1, m = 0``.
    """
    q = 1.0 - alpha
    t_n = (1.0 - alpha**n) / (q * alpha**n)
    w_m = (1.0 - q**m) / (alpha * q**m)
    return 1.0 / (t_n + w_m)


@validated
def design_rate_per_unit_year(
    alpha: Level, n: PositiveInt = 1, m: NonNegInt = 0, tests_per_year: PositiveFloat = DAYS_PER_YEAR
) -> float:
    """Per-test design level to false openings per unit-year: ``opening_rate(alpha, n, m) x tests_per_year``.

    Parameters
        ----------
        alpha:
            per-test level of the published design.
        n, m:
            on- and off-delay of its alarm logic (1 and 0 for a plain per-test alarm).
        tests_per_year:
            tests per unit-year (365.25 for daily tests).

    Returns
        -------
        float, design false openings per unit-year.
    """
    return opening_rate(alpha, n, m) * tests_per_year


@validated
def level_for_rate(
    rate_per_year: PositiveFloat, n: PositiveInt, m: NonNegInt = 0, tests_per_year: PositiveFloat = DAYS_PER_YEAR
) -> tuple[float, bool]:
    """Per-test level whose openings per unit-year equal ``rate_per_year`` (increasing branch of the renewal formula).

    Parameters
        ----------
        rate_per_year:
            target false openings per unit-year.
        n, m:
            on- and off-delay of the alarm logic.
        tests_per_year:
            tests per unit-year.

    Returns
        -------
        (alpha, resolvable): ``resolvable`` is False when the target exceeds the largest rate the rule can produce;
        alpha is then the level of that maximum.
    """
    target = rate_per_year / tests_per_year
    grid = np.geomspace(1e-14, 0.999, 4000)
    lam = np.array([opening_rate(float(a), n, m) for a in grid])
    peak = int(np.argmax(lam))
    if target >= lam[peak]:
        return float(grid[peak]), False
    root = brentq(lambda a: opening_rate(a, n, m) - target, grid[0], grid[peak], xtol=1e-15, rtol=1e-12)
    return float(root), True


@validated
def poisson_oracle(
    unit_years: PositiveFloat,
    eps: PositiveFloat,
    band: tuple[float, float] = BAND,
    min_expected: PositiveFloat = UNRESOLVABLE_EXPECTED,
) -> dict[str, float | bool]:
    """Probability that a calibrated i.i.d. method (false openings ~ Poisson(eps x unit_years)) passes a cell.

    Parameters
        ----------
        unit_years:
            exposure of the cell.
        eps:
            target false openings per unit-year.
        band:
            two-sided band as multiples of the target (default ours, [0.5, 1.2]).
        min_expected:
            expected false alarms under which the cell is marked unresolvable.

    Returns
        -------
        dict with ``mu`` (expected false alarms), ``p_band`` (count in the band), ``p_le_eps`` (count <= eps x
        unit-years) and ``p_le_12eps`` (count <= band upper x eps x unit-years; the 1.2 of the default band), and
        ``unresolvable``.
    """
    mu = eps * unit_years
    lo = math.ceil(band[0] * mu - 1e-9)
    hi = math.floor(band[1] * mu + 1e-9)
    p_band = float(stats.poisson.cdf(hi, mu) - stats.poisson.cdf(lo - 1, mu)) if hi >= lo else 0.0
    return {
        "mu": mu,
        "p_band": p_band,
        "p_le_eps": float(stats.poisson.cdf(math.floor(mu + 1e-9), mu)),
        "p_le_12eps": float(stats.poisson.cdf(hi, mu)),
        "unresolvable": bool(mu < min_expected),
    }
