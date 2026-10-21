import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from anomalydetection.baselines_rate import (
    _project,
    _w1_grad_beta,
    acas_pvalues,
    bridges_threshold,
    martinez_gil,
    shin_cfar,
)
from anomalydetection.controller import gaussian_cut, target_rate


def _frame(rows) -> pd.DataFrame:
    rows = np.asarray(rows, dtype=float)
    return pd.DataFrame(rows, index=pd.date_range("2021-01-01", periods=len(rows), freq="D"))


def _scores(seed: int = 0, T: int = 300, N: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, N))
    z[100:160, 0] -= 8.0
    z[rng.random((T, N)) < 0.03] = np.nan
    return _frame(z)


# ─── Shin & Choi (2020) ───────────────────────────────────


def test_shin_pid_update_on_a_hand_computed_case() -> None:
    z = _frame([[-2.0, 0, 0, 0], [0, 0, 0, 0], [np.nan] * 4, [0, 0, 0, 0]])
    res = shin_cfar(z, 5.0, gain_k=1.0, gamma=1.0, k_p=1.0, k_i=1.0, dt=1.0, window=2, deadband=0.0, k0=1.0,
                    target=0.1, n=1, off_delay=1)  # fmt: skip
    # day 1: rho_E = 0.25, e = -0.15, int = -0.15, de = 0: u = -2 (0 - 0.15 - 0.15) = 0.6
    # day 2: rho_E = (0.25 + 0) / 2, e = -0.025, int = -0.175, de = 0.125: u = -2 (0.125 - 0.025 - 0.175) = 0.15
    # day 3: NaN-only, hold; day 4: rho_E = 0, e = 0.1, int = -0.075, de = 0.125: u = -2 (0.125 + 0.1 - 0.075)
    np.testing.assert_allclose(res.daily["k"], [1.0, 1.6, 1.15, 1.15])
    np.testing.assert_allclose(res.daily["rho_e"].iloc[1:3], [0.25, 0.125])
    assert res.report.k_end == pytest.approx(1.0 - 2 * 0.15)
    assert res.alarms.iloc[0, 0]


def test_shin_deadband_holds_the_threshold() -> None:
    z = _frame([[-2.0, 0, 0, 0], [0, 0, 0, 0]])
    res = shin_cfar(z, 5.0, k0=1.0, target=0.1, dt=1.0, deadband=10.0, n=1, off_delay=1)
    assert (res.daily["k"] == 1.0).all() and res.report.k_end == 1.0
    default = shin_cfar(_scores(1), 5.0)
    assert default.report.k_start == gaussian_cut(5.0) and default.report.method == "shin_cfar"


# ─── Martinez Gil et al. (2026) ───────────────────────────


def test_w1_gradient_and_projection() -> None:
    np.testing.assert_allclose(_w1_grad_beta(np.array([0.1, 0.9])), [2 * 0.1 - 0.5, 2 * 0.9 - 1.5])
    np.testing.assert_allclose(_w1_grad_beta(np.array([0.9, 0.95])), [0.5, 2 * 0.95 - 1.5])  # 0.9 above bucket 1
    np.testing.assert_allclose(_w1_grad_beta(np.array([0.05, 0.1])), [2 * 0.05 - 0.5, -0.5])  # 0.1 below bucket 2
    np.testing.assert_allclose(_project(np.array([0.2, 0.2, 0.2]), 1.5), [0.5, 0.5, 0.5], atol=1e-9)
    np.testing.assert_allclose(_project(np.array([1.4, -0.3, 0.5]), 1.0), [1.0, 0.0, 0.5])


def test_acas_pvalues_without_weight_updates_are_conformal_ranks() -> None:
    hist = _frame([[0.0], [1.0], [2.0]])  # s = -z: 0, -1, -2
    z = _frame([[-5.0], [0.5], [np.nan], [-1.5]])  # s = 5, -0.5, NaN, 1.5
    beta = acas_pvalues(z, warm_history=hist, alpha_c=0.25, n_past=3, batch=1000)
    # n_c = 3 past scores with weight 1: beta = (1 + #{past s >= S}) / 4
    np.testing.assert_allclose(beta[0].to_numpy(), [1 / 4, 2 / 4, np.nan, 2 / 4])  # last: past (-2, 5, -0.5)


def test_acas_weight_updates_keep_the_constraints_and_change_beta() -> None:
    z = _scores(2, T=200, N=3)
    fixed = acas_pvalues(z, alpha_c=0.1, batch=10_000)
    learned = acas_pvalues(z, alpha_c=0.1, batch=5, lr=0.5)
    b = learned.to_numpy()
    ok = ~np.isnan(b)
    assert ok.sum() > 400 and (b[ok] > 0).all() and (b[ok] <= 1).all()
    assert not np.allclose(b[ok], fixed.to_numpy()[ok])
    assert np.isnan(b[:9]).all()  # n_c = 9 past values needed


def test_martinez_gil_alarms_exactly_when_beta_below_alpha() -> None:
    z = _scores(3)
    hist = _scores(4)
    level = 0.02
    res = martinez_gil(z, 5.0, alpha=level, warm_history=hist, n=1, off_delay=1)
    beta = acas_pvalues(z, warm_history=hist, alpha_c=level).to_numpy()
    ok = ~np.isnan(beta)
    np.testing.assert_array_equal(res.alarms.to_numpy()[ok], (beta < level)[ok])
    assert res.alarms.to_numpy().any() and res.report.k_end == pytest.approx(-ndtri(level))
    short = martinez_gil(z, 5.0)  # default alpha_c = r*: about 600 past days per unit needed
    assert short.daily["n_pvalues"].sum() == 0 and not short.alarms.to_numpy().any()


# ─── Bridges et al. (2017) ────────────────────────────────


def test_bridges_threshold_follows_the_data_rate() -> None:
    hist = _frame([[1.0, 1.0], [-1.0, -1.0]] * 20)  # mean 0, sd 1 for both units
    z = _frame([[-0.5, -0.5], [-0.5, np.nan], [-0.5, -0.5]])
    budget = 1000.0
    res = bridges_threshold(z, budget, warm_history=hist, min_obs=10, n=1, off_delay=1)
    r = target_rate(budget) * 2  # budgeted alerts per day
    beta = np.array([r / 2, r / 1, r / 2])
    np.testing.assert_allclose(res.daily["beta"], beta)
    np.testing.assert_allclose(res.daily["k"], -ndtri(beta))
    two = bridges_threshold(z, budget, warm_history=hist, min_obs=10, two_sided=True, n=1, off_delay=1)
    np.testing.assert_allclose(two.daily["k"], -ndtri(beta / 2))
    smooth = bridges_threshold(z, budget, warm_history=hist, min_obs=10, rate_window=2, n=1, off_delay=1)
    np.testing.assert_allclose(smooth.daily["beta"], [r / 2, r / 1.5, r / 1.5])


def test_bridges_model_uses_all_previous_observations() -> None:
    hist = _frame([[1.0], [-1.0]] * 20)
    z = _frame([[3.0], [-2.0]])
    res = bridges_threshold(z, 1.0, warm_history=hist, min_obs=10, n=1, off_delay=1)
    assert res.report.exceedances == 0
    # day 2 uses mean / sd of the history and day 1: 41 values
    values = np.r_[np.tile([1.0, -1.0], 20), 3.0]
    u = (-2.0 - values.mean()) / values.std()
    big = bridges_threshold(z, 3000.0, warm_history=hist, min_obs=10, n=1, off_delay=1)
    assert big.daily["k"].iloc[1] == pytest.approx(-ndtri(min(1.0, target_rate(3000.0))))
    assert bool(big.alarms.iloc[1, 0]) == bool(u < -big.daily["k"].iloc[1])
    cold = bridges_threshold(z, 1.0, min_obs=10)  # no history: no model yet, nothing scored
    assert cold.report.exposure == 0 and math.isinf(cold.daily["k"].iloc[0])


def test_rate_baselines_check_the_target_level() -> None:
    with pytest.raises(ValueError, match="target level"):
        shin_cfar(_scores(5), 4000.0)  # r* > 1


# ─── Farouq et al. (2022) ─────────────────────────────────


def test_farouq_pvalue_is_the_own_past_rank_on_a_hand_computed_case() -> None:
    from anomalydetection.baselines_rate import farouq_pvalues

    z = _frame([[0.0], [1.0], [-1.0], [np.nan], [-3.0], [2.0]])
    p = farouq_pvalues(z, min_past=2)
    # alpha = -z = [0, -1, 1, nan, 3, -2]; day 2: past {0, -1}, alpha 1 -> ge 0 -> p = 1 / 3
    # day 4: past {0, -1, 1} (nan skipped), alpha 3 -> p = 1 / 4; day 5: alpha -2, past {0, -1, 1, 3} all >= -> 5 / 5
    assert p.iloc[:2, 0].isna().all() and np.isnan(p.iloc[3, 0])
    np.testing.assert_allclose(p.iloc[[2, 4, 5], 0], [1 / 3, 1 / 4, 1.0])
    # window 2 on day 4 sees rows 2, 3 = {1, nan}: one valid past value < min_past -> no p-value
    sliding = farouq_pvalues(z, window=2, min_past=2)
    assert np.isnan(sliding.iloc[4, 0]) and sliding.iloc[2, 0] == pytest.approx(1 / 3)
    warm = farouq_pvalues(z.iloc[3:], warm_history=z.iloc[:3], min_past=2)
    np.testing.assert_allclose(warm.iloc[[1, 2], 0], [1 / 4, 1.0])


def test_farouq_alarms_when_p_is_at_most_the_level_and_has_a_resolution_limit() -> None:
    from anomalydetection.baselines_rate import farouq_conformal, farouq_pvalues

    z = _scores(2, T=400, N=10)
    p = farouq_pvalues(z)
    res = farouq_conformal(z, 5.0, target=0.05)
    hits = (p <= 0.05).to_numpy()
    assert res.report.method == "farouq_conformal" and res.report.n_open >= 1
    assert res.alarms.to_numpy()[hits].all()  # n = 1, off_delay = 1: an alarm exactly on days with p <= level
    valid = p.notna().to_numpy()  # NaN p-values hold the state; elsewhere alarm == (p <= level)
    assert (res.alarms.to_numpy()[valid] == hits[valid]).all()
    # resolution: with 30 past values p >= 1 / 31 > 0.01, so nothing alarms before 99 past values
    tight = farouq_conformal(z, 5.0, target=0.01, min_past=30)
    assert not tight.alarms.iloc[:99].to_numpy().any()
    assert res.daily["n_pvalues"].max() <= 10


def test_farouq_is_causal_and_checks_the_level() -> None:
    from anomalydetection.baselines_rate import farouq_conformal

    z = _scores(3, T=300, N=8)
    full = farouq_conformal(z, 5.0, target=0.05)
    part = farouq_conformal(z.iloc[:200], 5.0, target=0.05)
    assert full.alarms.iloc[:200].equals(part.alarms)
    with pytest.raises(ValueError):
        farouq_conformal(z, 5.0, target=0.0)
