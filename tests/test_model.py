"""Behaviour of the revised fleet contamination estimator on hand-made score matrices."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from anomalydetection.core.model import (
    MAX_CONTAMINATION,
    MIN_CONTAMINATION,
    estimate_contamination,
    evaluate_model,
    fit_model,
    fleet_score,
    pick_model,
    train_model,
)

RATES = {"u0": 0.02, "u1": 0.05, "u2": 0.1, "u3": 0.2}
N_UNITS, N_STEPS = 40, 2000


def _scores(rates: dict[str, float] = RATES, shift: float = 10.0, seed: int = 0) -> pd.DataFrame:
    """Gaussian null scores (time x unit); unit u gets `rates[u] * N_STEPS` samples raised by `shift`."""
    rng = np.random.default_rng(seed)
    units = list(rates) + [f"h{i}" for i in range(N_UNITS - len(rates))]
    scores = pd.DataFrame(rng.normal(size=(N_STEPS, N_UNITS)), columns=units)
    for unit, rate in rates.items():
        scores.loc[rng.choice(N_STEPS, round(rate * N_STEPS), replace=False), unit] += shift
    return scores


@pytest.mark.parametrize("null", ["fleet", "gaussian"])
def test_estimate_contamination_known_rates_recovered(null: Literal["fleet", "gaussian"]) -> None:
    # Arrange
    scores = _scores()
    # Act
    c_hat = estimate_contamination(scores, null=null)
    # Assert
    for unit, rate in RATES.items():
        assert c_hat[unit] == pytest.approx(rate, abs=0.01)
    assert c_hat.drop(list(RATES)).max() < 0.005


def test_estimate_contamination_log_gaussian_null_fits_lognormal_scores() -> None:
    scores = _scores().transform(np.exp)  # positive, right-skewed; Gaussian after the log
    c_hat = estimate_contamination(scores, null="log-gaussian")
    assert c_hat["u2"] == pytest.approx(0.1, abs=0.01)
    assert c_hat.drop(list(RATES)).max() < 0.005


def test_estimate_contamination_low_scores_count_only_when_two_sided() -> None:
    scores = _scores(rates={"u0": 0.1}, shift=-10.0)
    assert estimate_contamination(scores)["u0"] < 0.005
    assert estimate_contamination(scores, two_sided=True)["u0"] == pytest.approx(0.1, abs=0.01)


def test_estimate_contamination_median_dispersion_resists_inflated_units() -> None:
    # Arrange: three units with a 1000x spread, as faulty sensors would have
    scores = _scores()
    noisy = ["h0", "h1", "h2"]
    scores[noisy] *= 1000
    # Act
    robust = estimate_contamination(scores, dispersion="median")
    mean = estimate_contamination(scores, dispersion="mean", null="gaussian")
    # Assert: the mean-of-stds dispersion explodes and hides every fault; the median does not move
    assert robust["u2"] == pytest.approx(0.1, abs=0.01)
    assert (mean.drop(noisy) == MIN_CONTAMINATION).all()


def test_estimate_contamination_prior_strength_limits() -> None:
    scores = _scores()
    plain = estimate_contamination(scores)
    pd.testing.assert_series_equal(estimate_contamination(scores, prior=0.3, prior_strength=0), plain)
    shrunk = estimate_contamination(scores, prior=0.3, prior_strength=1e12)
    assert np.allclose(shrunk, 0.3)
    halfway = estimate_contamination(scores, prior=0.3, prior_strength=N_STEPS)  # m = n_i: midpoint, unclipped x
    assert halfway["u3"] == pytest.approx((plain["u3"] + 0.3) / 2)


def test_estimate_contamination_prior_must_be_valid_contamination() -> None:
    with pytest.raises(ValueError, match="prior"):
        estimate_contamination(_scores(), prior=0.6, prior_strength=1)


def test_estimate_contamination_common_mode_cancels_fleet_wide_shift() -> None:
    # Arrange: snow-like fleet-wide events on 10 % of the steps plus a slow drift, added to every unit
    rng = np.random.default_rng(1)
    scores = _scores()
    common = np.linspace(0, 5, N_STEPS) + 30 * (rng.random(N_STEPS) < 0.1)
    shifted = scores.add(common, axis=0)
    # Act / Assert
    expected = estimate_contamination(scores)
    pd.testing.assert_series_equal(estimate_contamination(shifted), expected, atol=1e-12)
    assert not np.allclose(estimate_contamination(shifted, common_mode=False), expected, atol=0.01)


def test_estimate_contamination_stays_within_clip_bounds() -> None:
    scores = _scores()
    scores["h0"] = np.where(np.arange(N_STEPS) % 2, 10.0, -10.0)  # bimodal: every sample beyond k two-sided
    c_hat = estimate_contamination(scores, two_sided=True, null="gaussian")
    assert c_hat["h0"] == MAX_CONTAMINATION
    assert c_hat.between(MIN_CONTAMINATION, MAX_CONTAMINATION).all()
    assert (estimate_contamination(_scores(rates={}))[lambda c: c > MIN_CONTAMINATION] < 0.005).all()


def test_estimate_contamination_constant_scores_raise() -> None:
    with pytest.raises(ValueError, match="dispersion is zero"):
        estimate_contamination(pd.DataFrame(np.ones((20, 5))))


def test_fleet_score_is_per_time_median() -> None:
    scores = _scores()
    pd.testing.assert_series_equal(fleet_score(scores), scores.median(axis=1))


def _fleet(n_units: int = 6, n_steps: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    columns = pd.MultiIndex.from_product([["x0", "x1"], [f"u{i}" for i in range(n_units)]])
    index = pd.date_range("2021-06-17", periods=n_steps, freq="D")
    return pd.DataFrame(rng.normal(size=(n_steps, 2 * n_units)), index=index, columns=columns)


def test_evaluate_model_returns_each_unit_once() -> None:
    X = _fleet()
    alarms, scores = evaluate_model(train_model(X), X)
    units = list(X.columns.get_level_values(-1).unique())
    assert list(alarms.columns) == units and list(scores.columns) == units
    assert alarms.columns.is_unique and scores.shape == (len(X), len(units))


def test_train_model_passes_estimator_kwargs() -> None:
    models = train_model(_fleet(), prior=0.1, prior_strength=1e12)
    assert all(m.contamination == pytest.approx(0.1) for m in models.values())


@pytest.mark.parametrize("classifier", ["IForest", "CBLOF", "PCA"])
def test_pick_model_passes_explicit_random_state(classifier: str) -> None:
    assert pick_model(classifier, random_state_num=7).random_state == 7


def test_fit_model_seed_reproducible() -> None:
    X = _fleet().xs("u0", level=-1, axis=1)
    first = fit_model(X, "IForest", random_state_num=3).decision_scores_
    np.testing.assert_array_equal(first, fit_model(X, "IForest", random_state_num=3).decision_scores_)
    assert not np.array_equal(first, fit_model(X, "IForest", random_state_num=4).decision_scores_)
