"""Per-unit level allocation under a fixed fleet budget (allocation.allocate_levels)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from anomalydetection.allocation import Rule, allocate_levels

ALPHA = 5 / (100 * 365.25 / 12)


def _values(n: int = 50, sigma: float = 0.5, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(np.exp(sigma * rng.normal(size=n)), index=[f"u{i:02d}" for i in range(n)])


@pytest.mark.parametrize("rule", ["uniform", "proportional", "spjotvoll"])
def test_allocate_levels_any_rule_keeps_fleet_budget_and_bounds(rule: Rule) -> None:
    v = _values()
    a = allocate_levels(v, ALPHA, rule=rule, lower=0.5, upper=3.0)
    assert a.index.equals(v.index)
    assert a.mean() == pytest.approx(ALPHA, rel=1e-9)
    assert a.min() >= 0.5 * ALPHA * (1 - 1e-12)
    assert a.max() <= 3.0 * ALPHA * (1 + 1e-12)


@pytest.mark.parametrize("rule", ["proportional", "spjotvoll"])
def test_allocate_levels_equal_values_gives_uniform(rule: Rule) -> None:
    a = allocate_levels(pd.Series(2.0, index=list("abcd")), ALPHA, rule=rule)
    assert np.allclose(a, ALPHA)


@pytest.mark.parametrize("rule", ["proportional", "spjotvoll"])
def test_allocate_levels_larger_value_gets_larger_level(rule: Rule) -> None:
    v = _values()
    a = allocate_levels(v, ALPHA, rule=rule)
    order = np.argsort(v.to_numpy())
    assert (np.diff(a.to_numpy()[order]) >= -1e-15).all()
    assert a[v.idxmax()] > ALPHA > a[v.idxmin()]


def test_allocate_levels_proportional_without_clipping_is_exact() -> None:
    v = pd.Series([1.0, 2.0, 3.0], index=list("abc"))
    a = allocate_levels(v, ALPHA, rule="proportional", lower=0.0, upper=10.0)
    assert np.allclose(a / ALPHA, v / v.mean())


def test_allocate_levels_value_scale_does_not_matter() -> None:
    v = _values()
    assert np.allclose(allocate_levels(v, ALPHA), allocate_levels(1000 * v, ALPHA))


def test_allocate_levels_spjotvoll_interior_units_meet_kkt() -> None:
    v, mu = _values(sigma=0.3), 2.0
    a = allocate_levels(v, ALPHA, rule="spjotvoll", shift=mu, lower=0.0, upper=20.0)
    z = norm.isf(a.to_numpy())
    marginal = v.to_numpy() * norm.pdf(z - mu) / norm.pdf(z)  # value x likelihood ratio at the threshold
    assert np.allclose(marginal, marginal[0], rtol=1e-6)


def test_allocate_levels_spjotvoll_beats_uniform_on_its_objective() -> None:
    v, mu = _values(), float(norm.isf(ALPHA))

    def objective(levels: pd.Series) -> float:
        return float((v * norm.sf(norm.isf(levels.to_numpy()) - mu)).sum())

    best = objective(allocate_levels(v, ALPHA, rule="spjotvoll", shift=mu))
    assert best > objective(allocate_levels(v, ALPHA, rule="uniform"))
    assert best >= objective(allocate_levels(v, ALPHA, rule="proportional")) - 1e-12


def test_allocate_levels_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="> 0"):
        allocate_levels(pd.Series([1.0, 0.0]), ALPHA)
    with pytest.raises(ValueError, match="< 1"):
        allocate_levels(pd.Series([1.0, 2.0]), 0.3, upper=4.0)
    with pytest.raises(ValueError):
        allocate_levels(pd.Series([1.0, 2.0]), ALPHA, lower=1.5)
