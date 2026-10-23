"""Tests of the two-way block bootstrap and Holm's step-down (``anomalydetection.blockboot``)."""

import numpy as np
import pytest

from anomalydetection.blockboot import (
    bootstrap_p,
    holm,
    percentile_interval,
    stratified_counts,
    two_way_ratio,
)


def test_stratified_counts_sum_to_the_stratum_size() -> None:
    # Arrange
    strata = np.array([0, 0, 0, 1, 1, 2])
    # Act
    c = stratified_counts(strata, 50, seed=3)
    # Assert
    assert c.shape == (50, 6)
    assert np.all(c[:, :3].sum(axis=1) == 3)
    assert np.all(c[:, 3:5].sum(axis=1) == 2)
    assert np.all(c[:, 5] == 1)


def test_two_way_ratio_without_resampling_is_the_plain_ratio() -> None:
    # Arrange: every block drawn once
    unit = np.array([0, 0, 1, 1, 2])
    month = np.array([0, 1, 0, 1, 1])
    num = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    ones_u, ones_m = np.ones((4, 3)), np.ones((4, 2))
    # Act
    r = two_way_ratio(num, np.ones(5), unit, month, ones_u, ones_m)
    # Assert
    assert np.allclose(r, 0.6)


def test_two_way_interval_is_wider_than_unit_only_when_months_share_a_shock() -> None:
    # Arrange: detection depends on the month only (a fleet-wide event), units are exchangeable
    rng = np.random.default_rng(0)
    n_u, n_m = 30, 24
    shock = rng.random(n_m) < 0.5
    unit = np.repeat(np.arange(n_u), n_m)
    month = np.tile(np.arange(n_m), n_u)
    det = shock[month].astype(float)
    uc = stratified_counts(np.zeros(n_u, dtype=int), 1000, seed=1)
    mc = stratified_counts(np.zeros(n_m, dtype=int), 1000, seed=2)
    # Act
    one_way = two_way_ratio(det, np.ones_like(det), unit, month, uc, np.ones_like(mc))
    two_way = two_way_ratio(det, np.ones_like(det), unit, month, uc, mc)
    # Assert
    w1 = np.subtract(*percentile_interval(one_way)[::-1])
    w2 = np.subtract(*percentile_interval(two_way)[::-1])
    assert w2 > 5 * w1


def test_two_way_ratio_paired_columns_share_the_draws() -> None:
    # Arrange: method B detects exactly what A detects plus a constant 0.1 share
    rng = np.random.default_rng(4)
    unit = rng.integers(0, 10, 200)
    month = rng.integers(0, 12, 200)
    a = (rng.random(200) < 0.3).astype(float)
    num = np.column_stack([a, a])
    uc = stratified_counts(np.zeros(10, dtype=int), 200, seed=5)
    mc = stratified_counts(np.zeros(12, dtype=int), 200, seed=6)
    # Act
    r = two_way_ratio(num, np.ones(200), unit, month, uc, mc)
    # Assert
    assert np.array_equal(r[:, 0], r[:, 1])


def test_holm_matches_the_textbook_example() -> None:
    # Arrange / Act
    adj = holm(np.array([0.01, 0.04, 0.03]))
    # Assert
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_bootstrap_p_symmetric_and_floored() -> None:
    # Arrange
    d = np.linspace(-1, 1, 1001)
    # Act / Assert
    assert bootstrap_p(d) == pytest.approx(1.0, abs=0.01)
    assert bootstrap_p(np.linspace(0.1, 1, 500)) == pytest.approx(1 / 500)
