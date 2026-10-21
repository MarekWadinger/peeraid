"""Unequal per-unit significance levels that keep the fleet's false-ticket budget (energy-weighted allocation).

``conformal_peer`` gives every unit the level alpha = B / (100 DAYS_PER_MONTH). ``allocate_levels`` gives unit i
its own level alpha_i = w_i alpha with mean(w) = 1 (sum alpha_i = N alpha) and lower * alpha <= alpha_i <=
upper * alpha, from a label-free value v_i of the unit (rated capacity or typical production: the energy at stake
if it fails). The fleet guarantee survives because only the sum of the levels enters it (weighted Bonferroni,
linearity of expectation; ``research/directions/energy_budget.md``): if each unit's daily p-value is super-uniform
under the null, the expected number of false alarm days per day, and so of false tickets, is <= sum alpha_i =
N alpha whatever the dependence between units.

Rules (fixed before seeing labels; ``value`` and the design shift are the only inputs):

- ``"uniform"``: alpha_i = alpha.
- ``"proportional"``: w_i proportional to v_i ** ``gamma``, water-filled into the bounds.
- ``"spjotvoll"``: maximise sum_i v_i * beta(alpha_i) with the Gaussian power beta(a) = 1 - Phi(Phi^-1(1 - a) -
  mu) of a one-sided shift ``shift`` = mu (Spjotvoll 1972; closed form of Rubin, Dudoit & van der Laan 2006 and
  Roeder & Wasserman 2009 with value weights): at an interior optimum v_i phi(z_i - mu) / phi(z_i) is equal for all
  units, so z_i = mu / 2 + (c - log v_i) / mu and alpha_i = 1 - Phi(z_i); c is set by sum alpha_i = N alpha, and
  units at a bound are clipped (KKT, water-filling). Default mu = Phi^-1(1 - alpha): the design fault is detected
  with probability 1/2 at the uniform level; then log(alpha_i / alpha) is about log v_i, i.e. close to
  ``"proportional"`` with gamma = 1 (larger mu flattens the weights, smaller mu sharpens them).
"""

from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat
from scipy.stats import norm

from anomalydetection._validation import OpenFraction, validated

type Rule = Literal["uniform", "proportional", "spjotvoll"]

_ITERATIONS = 200


def _fill(level_of, lo: float, hi: float, target: float, a: float, b: float) -> np.ndarray:
    """Bisect the scalar s in [a, b] so that mean(clip(level_of(s), lo, hi)) = target; level_of increasing in s."""
    for _ in range(_ITERATIONS):
        mid = 0.5 * (a + b)
        if np.clip(level_of(mid), lo, hi).mean() < target:
            a = mid
        else:
            b = mid
    return np.clip(level_of(0.5 * (a + b)), lo, hi)


@validated
def allocate_levels(
    value: pd.Series,
    alpha: OpenFraction,
    rule: Rule = "spjotvoll",
    shift: PositiveFloat | None = None,
    gamma: Annotated[float, Field(ge=0)] = 1.0,
    lower: Annotated[float, Field(ge=0, le=1)] = 0.5,
    upper: Annotated[float, Field(ge=1)] = 4.0,
) -> pd.Series:
    """Return per-unit levels alpha_i with mean exactly ``alpha``, bounded by ``lower`` and ``upper`` times alpha.

    Parameters
        ----------
        value:
            label-free value of each unit (index = unit), > 0: rated capacity or typical production.
        alpha:
            the uniform level (fleet mean), e.g. B / (100 DAYS_PER_MONTH).
        rule:
            "uniform", "proportional" (w ~ value ** gamma) or "spjotvoll" (value-weighted Gaussian-power optimum).
        shift:
            design shift mu of "spjotvoll" in standard units; None = Phi^-1(1 - alpha).
        gamma:
            exponent of "proportional" (0 = uniform).
        lower, upper:
            bounds of w_i = alpha_i / alpha. ``lower`` keeps every unit monitorable (a rank p-value over a pool of
            n values cannot go below 1 / n, so alpha_i < 1 / n silences the unit); ``upper`` limits one unit's
            share of the budget. alpha * upper must stay below 1.

    Returns
        -------
        pd.Series of levels, index = ``value.index``; mean = alpha up to 1e-9 relative.
    """
    v = value.to_numpy(dtype=float)
    if not len(v) or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("value must be non-empty, finite and > 0")
    if alpha * upper >= 1:
        raise ValueError(f"alpha * upper = {alpha * upper} must be < 1")
    lo, hi = lower * alpha, upper * alpha
    v = v / np.exp(np.log(v).mean())  # geometric mean 1: the solution does not depend on the unit of value
    if rule == "uniform" or (rule == "proportional" and gamma == 0) or np.allclose(v, 1):
        levels = np.full(len(v), alpha)
    elif rule == "proportional":
        base = v**gamma
        levels = _fill(lambda s: np.exp(s) * alpha * base, lo, hi, alpha, -50.0, 50.0)
    else:
        mu = float(norm.isf(alpha)) if shift is None else shift
        log_v = np.log(v)
        levels = _fill(lambda s: norm.sf(mu / 2 + (-s - log_v) / mu), lo, hi, alpha, -200.0, 200.0)
    if not np.isclose(levels.mean(), alpha, rtol=1e-9, atol=0):
        raise RuntimeError(f"allocation did not meet the budget: mean {levels.mean()} != {alpha}")
    return pd.Series(levels, index=value.index, name="alpha")
