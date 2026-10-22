"""Tests of the scoring tools: renewal conversion and Poisson oracle (``anomalydetection.scoring``)."""

import numpy as np
import pytest
from scipy import stats

from anomalydetection.scoring import design_rate_per_unit_year, level_for_rate, opening_rate, poisson_oracle


def _simulate_openings(alpha: float, n: int, m: int, steps: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    exceed = rng.random(steps) < alpha
    on, run_on, run_off, opens = False, 0, 0, 0
    for e in exceed:
        if not on:
            run_on = run_on + 1 if e else 0
            if run_on >= n:
                on, run_off, opens = True, 0, opens + 1
        else:
            run_off = 0 if e else run_off + 1
            if run_off >= m:
                on, run_on = False, 0
    return opens / steps


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.2, 0.7])
def test_opening_rate_plain_per_test_alarm_equals_the_level(alpha: float) -> None:
    # Arrange / Act / Assert
    assert opening_rate(alpha, 1, 0) == pytest.approx(alpha)


@pytest.mark.parametrize(("alpha", "n", "m"), [(0.2, 2, 3), (0.3, 3, 2), (0.15, 1, 4)])
def test_opening_rate_matches_a_simulation_of_the_n_on_m_off_logic(alpha: float, n: int, m: int) -> None:
    # Arrange
    expected = opening_rate(alpha, n, m)
    # Act
    simulated = _simulate_openings(alpha, n, m, 400_000, seed=1)
    # Assert
    assert simulated == pytest.approx(expected, rel=0.05)


def test_opening_rate_values_are_those_of_the_previous_implementation() -> None:
    # Regression: the numbers of the former experiments/jam_engine.py implementation (runs of 2026-10-22)
    assert opening_rate(0.01, 2, 7) == pytest.approx(9.893850251235572e-05, rel=1e-12)
    assert opening_rate(0.05, 3, 5) == pytest.approx(0.000118682428852489, rel=1e-12)
    assert level_for_rate(0.5, 2, 7)[0] == pytest.approx(0.03790694350856418, rel=1e-9)
    assert level_for_rate(0.5, 3, 0)[0] == pytest.approx(0.11561723991966248, rel=1e-9)


def test_design_rate_daily_tests_converted_to_unit_years() -> None:
    # Arrange: Papatheou / Ali alpha = 0.01 per day, Leloux 0.003 per test
    # Act / Assert
    assert design_rate_per_unit_year(0.01) == pytest.approx(3.6525)
    assert design_rate_per_unit_year(0.003) == pytest.approx(1.09575)
    assert design_rate_per_unit_year(0.01, tests_per_year=8766.0) == pytest.approx(87.66)


def test_level_for_rate_inverts_the_conversion() -> None:
    # Arrange
    rate = 0.5
    # Act
    alpha, resolvable = level_for_rate(rate, 2, 7)
    # Assert
    assert resolvable
    assert design_rate_per_unit_year(alpha, 2, 7) == pytest.approx(rate, rel=1e-9)


def test_level_for_rate_target_above_the_rule_maximum_is_unresolvable() -> None:
    # Arrange: n = 1, m = 1 cannot open more often than once per two tests
    # Act
    _, resolvable = level_for_rate(1e6, 1, 1)
    # Assert
    assert not resolvable


def test_poisson_oracle_matches_the_count_distribution() -> None:
    # Arrange
    unit_years, eps = 100.0, 0.5
    mu = unit_years * eps
    # Act
    out = poisson_oracle(unit_years, eps)
    # Assert: band is counts 25 .. 60
    assert out["mu"] == pytest.approx(mu)
    assert out["p_band"] == pytest.approx(stats.poisson.cdf(60, mu) - stats.poisson.cdf(24, mu))
    assert out["p_le_eps"] == pytest.approx(stats.poisson.cdf(50, mu))
    assert out["p_le_12eps"] == pytest.approx(stats.poisson.cdf(60, mu))
    assert out["unresolvable"] is False


def test_poisson_oracle_few_expected_false_alarms_is_unresolvable() -> None:
    # Arrange / Act
    out = poisson_oracle(46.0, 0.1)
    # Assert: Kelmarsh eps = 0.1, 4.6 expected false alarms
    assert out["unresolvable"] is True
    assert out["p_band"] == pytest.approx(0.52, abs=0.01)
