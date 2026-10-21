"""Closed-loop control of a fleet's total ticket-opening rate (integral / adaptive-conformal-type threshold update).

The operator's constraint is crew capacity: B tickets per 100 unit-months in total (true and false). ``rate_control``
takes any daily per-unit statistic z (low = bad; e.g. ``daily_z``'s cross-sectional robust z of the peer residual),
opens a ticket when z < -k_t on ``n`` consecutive valid days (NaN days hold the counter and the alarm, as
``peer._hold``) and adapts the one fleet-wide cut k_t after every day:

    k_{t+1} = max(k_min, k_t + eta (O_t - r* N_t)),  r* = B / (100 DAYS_PER_MONTH),  eta = gain / (r* N DAYS_PER_MONTH)

O_t = tickets opened on day t (rising edges of the alarm state, exactly the openings of
``episodes.tickets_from_alarms``), N_t = units observed on day t, N = fleet size. ``gain`` is the rise of k caused
by one month's worth of target tickets in excess. While k_t >= k_max no ticket opens (open ones continue).

Guarantee (deterministic: any data, any dependence, any shift). Because max(k_min, x) >= x, the update telescopes:
for every window of days [s, t],

    sum_{u=s}^{t} (O_u - r* N_u) <= (k_{t+1} - k_s) / eta <= (k_max - k_min) / eta + N,

since k_s >= k_min and k_{t+1} <= k_max + eta N (above k_max nothing opens, so k only falls). Dividing by the
window's unit-days bounds the excess of the realised total rate over B. It says nothing about how the openings
split into true and false tickets, and it is one-sided (the k_min clamp lets a quiet fleet under-spend).
This is the integrator of Gibbs & Candes (2021, ACI) / Angelopoulos et al. (2023, conformal PID) applied to a count
of ticket openings instead of a coverage error (research/directions/rate_control.md).
"""

from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, PositiveInt

from anomalydetection._validation import validated
from anomalydetection.episodes import DAYS_PER_MONTH


@validated
def rate_control(
    z: pd.DataFrame,
    observed: pd.DataFrame,
    budget: PositiveFloat,
    gain: PositiveFloat = 0.5,
    k0: float = 3.0,
    k_min: float = 2.0,
    k_max: float = 8.0,
    n: PositiveInt = 3,
    exempt: Annotated[float, Field(gt=0)] | None = None,
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Run the ticket-rate loop on a statistic frame.

    Parameters
        ----------
        z:
            time x unit statistic, low = evidence of a deficit; NaN = no valid value that day (holds the state).
        observed:
            time x unit bool, units counted in the exposure N_t (same shape as ``z``).
        budget:
            setpoint B, total tickets per 100 unit-months.
        gain:
            rise of k per one month's worth of target tickets in excess (eta = gain / (r* N DAYS_PER_MONTH)).
        k0, k_min, k_max:
            initial cut, lower clamp, opening block (k0 is clipped into [k_min, k_max]).
        n:
            on-delay in valid days.
        exempt:
            if set, openings with z < -exempt on the opening day are not fed back (variant; the bound then covers
            only the other openings).

    Returns
        -------
        (alarms, k, eta): bool alarms time x unit, the cut k_t used on each day, and the step eta (so the any-window
        excess bound is (k_max - k_min) / eta + N tickets).
    """
    if z.shape != observed.shape:
        raise ValueError("z and observed must have the same shape")
    if not k_min < k_max:
        raise ValueError("k_min must be < k_max")
    values = z.to_numpy(dtype=float)
    n_obs = observed.to_numpy(bool).sum(axis=1)
    N = values.shape[1]
    r_star = budget / (100 * DAYS_PER_MONTH)
    eta = gain / (r_star * N * DAYS_PER_MONTH)
    k = min(max(k0, k_min), k_max)
    count = np.zeros(N)
    prev = np.zeros(N, dtype=bool)
    out = np.zeros(values.shape, dtype=bool)
    ks = np.zeros(len(values))
    for t, row in enumerate(values):
        ks[t] = k
        valid = ~np.isnan(row)
        count = np.where(valid, np.where(valid & (row < -k), count + 1, 0), count)
        want = count >= n
        if k >= k_max:
            want = want & prev
        new = want & ~prev
        if exempt is not None:
            new = new & ~(valid & (row < -exempt))
        k = max(k_min, k + eta * (float(new.sum()) - r_star * n_obs[t]))
        out[t] = want
        prev = want
    return pd.DataFrame(out, index=z.index, columns=z.columns), pd.Series(ks, index=z.index), eta
