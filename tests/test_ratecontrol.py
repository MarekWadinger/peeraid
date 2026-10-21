"""Tests of the closed-loop ticket-rate controller (``anomalydetection.ratecontrol``)."""

import numpy as np
import pandas as pd
import pytest

from anomalydetection.episodes import DAYS_PER_MONTH, tickets_from_alarms
from anomalydetection.peer import _condition, _hold
from anomalydetection.ratecontrol import rate_control


def _frame(values: np.ndarray) -> pd.DataFrame:
    index = pd.date_range("2021-01-01", periods=values.shape[0], freq="D")
    return pd.DataFrame(values, index=index, columns=[f"u{i}" for i in range(values.shape[1])])


def _openings(alarms: pd.DataFrame) -> np.ndarray:
    a = alarms.to_numpy()
    prev = np.vstack([np.zeros((1, a.shape[1]), dtype=bool), a[:-1]])
    return (a & ~prev).sum(axis=1)


def _max_window_excess(e: np.ndarray) -> float:
    best = cur = 0.0
    for x in e:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("gain", [0.1, 0.5, 2.0])
def test_rate_control_any_window_excess_within_bound_on_adversarial_data(seed: int, gain: float) -> None:
    # Arrange: heavy-tailed, drifting, serially dependent statistic with bursts of deep deficits and missing days
    rng = np.random.default_rng(seed)
    T, N = 400, 40
    drift = np.cumsum(rng.normal(0, 0.2, (T, N)), axis=0)
    z = rng.standard_t(2, (T, N)) + drift
    z[rng.random((T, N)) < 0.05] = np.nan
    z[150:170, :20] = -50.0  # simultaneous outage of half the fleet
    observed = _frame(~np.isnan(z))
    budget = 5.0
    # Act
    alarms, k, eta = rate_control(_frame(z), observed, budget=budget, gain=gain, k_min=2.0, k_max=8.0)
    # Assert
    r_star = budget / (100 * DAYS_PER_MONTH)
    e = _openings(alarms) - r_star * observed.to_numpy().sum(axis=1)
    assert _max_window_excess(e) <= (8.0 - 2.0) / eta + N + 1e-9
    assert len(tickets_from_alarms(alarms)) == int(_openings(alarms).sum())
    assert k.min() >= 2.0 and k.max() <= 8.0 + eta * N


def test_rate_control_long_run_rate_tracks_setpoint_on_stationary_noise() -> None:
    # Arrange
    rng = np.random.default_rng(0)
    T, N = 3000, 100
    z = rng.standard_normal((T, N))
    observed = _frame(np.ones((T, N), dtype=bool))
    # Act
    alarms, _, _ = rate_control(_frame(z), observed, budget=10.0, gain=0.5, n=1)
    # Assert
    rate = 100 * len(tickets_from_alarms(alarms)) / (T * N / DAYS_PER_MONTH)
    assert 9.0 < rate < 11.0


def test_rate_control_with_negligible_gain_equals_fixed_cut() -> None:
    # Arrange
    rng = np.random.default_rng(1)
    z = _frame(rng.standard_normal((200, 30)))
    z.iloc[5:9, 3] = np.nan
    observed = z.notna()
    # Act
    alarms, k, _ = rate_control(z, observed, budget=5.0, gain=1e-12, k0=1.5, k_min=1.0, n=3)
    # Assert
    expected = _hold(_condition(z.lt(-1.5), z.notna()), 3)
    assert np.allclose(k.to_numpy(), 1.5)
    assert alarms.equals(expected)


def test_rate_control_blocks_openings_above_k_max_and_is_causal() -> None:
    # Arrange
    rng = np.random.default_rng(2)
    z = rng.standard_normal((120, 20))
    z[:, :5] = -100.0  # five units always deep: a huge burst at the start drives k above k_max
    zf = _frame(z)
    observed = zf.notna()
    # Act
    alarms, k, _ = rate_control(zf, observed, budget=2.0, gain=2.0, n=1)
    z2 = z.copy()
    z2[60:] = -100.0
    alarms2, _, _ = rate_control(_frame(z2), observed, budget=2.0, gain=2.0, n=1)
    # Assert
    blocked = k.to_numpy() >= 8.0
    opened = _openings(alarms)
    assert blocked.any() and (opened[blocked] == 0).all()
    assert alarms.iloc[:60].equals(alarms2.iloc[:60])


def test_rate_control_rejects_mismatched_shapes() -> None:
    z = _frame(np.zeros((10, 3)))
    with pytest.raises(ValueError, match="same shape"):
        rate_control(z, z.iloc[:, :2].notna(), budget=1.0)
