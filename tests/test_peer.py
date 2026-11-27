"""Peer-residual detectors and their false-ticket calibration on tiny inline daily fleets."""

import numpy as np
import pandas as pd
import pytest

from anomalydetection import peer
from anomalydetection.baselines import fleet as fleet_knn
from anomalydetection.peer import (
    PEER_METHODS,
    calibrate_threshold,
    fleet_cusum,
    matched_threshold,
    peer_residuals,
    rule_xy,
    rule_xy_tickets,
    ticket_rate,
    unit_ticket_rates,
)


def _fleet(
    n_days: int,
    n_strings: int = 4,
    per_string: int = 9,
    sigma: float = 0.02,
    seed: int = 0,
    start: str = "2021-01-01",
    deficits: dict[str, tuple[int, int, float]] | None = None,
) -> pd.DataFrame:
    """Daily fleet (time x (feature, unit)), units "1.s.m": energy = weather_t * (1 + AR(1) noise) * (1 - loss).

    ``deficits`` maps a unit to (onset, end, loss) in day positions (end exclusive).
    """
    rng = np.random.default_rng(seed)
    units = [f"1.{s}.{m}" for s in range(1, n_strings + 1) for m in range(1, per_string + 1)]
    weather = np.exp(rng.normal(0, 0.4, n_days)) * (2 + np.sin(np.arange(n_days) / 30))
    eps = np.zeros((n_days, len(units)))
    shocks = rng.normal(0, sigma * np.sqrt(1 - 0.5**2), eps.shape)
    for t in range(1, n_days):
        eps[t] = 0.5 * eps[t - 1] + shocks[t]
    energy = weather[:, None] * (1 + eps)
    for unit, (onset, end, loss) in (deficits or {}).items():
        energy[onset:end, units.index(unit)] *= 1 - loss
    idx = pd.date_range(start, periods=n_days, freq="D", name="_time")
    values = pd.DataFrame(energy, index=idx, columns=units)
    yields = values.div(values.sum(axis=1), axis=0) * 10 * len(units)
    X = pd.concat({"Values": values, "Yields": yields}, axis=1)
    return X


def _scalar(threshold: float | dict[str, float]) -> float:
    assert isinstance(threshold, float)
    return threshold


def _split(X: pd.DataFrame, n_history: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return X.iloc[:n_history], X.iloc[n_history:]


# ─── Residuals ────────────────────────────────────────────────────────────────


def test_peer_residuals_cancel_a_common_multiplicative_factor() -> None:
    X = _fleet(60)
    factor = np.exp(np.random.default_rng(1).normal(0, 1, len(X)))
    scaled = X.mul(factor, axis=0)
    pd.testing.assert_frame_equal(peer_residuals(X), peer_residuals(scaled), rtol=1e-12, atol=1e-12)


def test_peer_residuals_groups_string_fleet_and_mapping() -> None:
    X = _fleet(30, n_strings=2, per_string=3)
    by_string = peer_residuals(X)
    units = by_string.columns
    mapping = {u: u.rsplit(".", 1)[0] for u in units}
    pd.testing.assert_frame_equal(by_string, peer_residuals(X, groups=mapping))
    by_fleet = peer_residuals(X, groups="fleet")
    expected = X["Values"].div(X["Values"].median(axis=1), axis=0) - 1
    pd.testing.assert_frame_equal(by_fleet, expected)
    # each string's median module has residual 0 (odd string size)
    assert (by_string.abs().T.groupby(units.str[:3]).min().T < 1e-15).all().all()


def test_peer_residuals_are_nan_on_zero_or_missing_peer_medians() -> None:
    X = _fleet(10, n_strings=2, per_string=3)
    X.iloc[2, X.columns.get_loc(("Values", "1.1.1"))] = np.nan
    string1 = [c for c in X.columns if c[0] == "Values" and c[1].startswith("1.1.")]
    X.loc[X.index[5], string1] = 0.0
    r = peer_residuals(X)
    assert np.isnan(r.iloc[2]["1.1.1"])
    assert r.iloc[5][[c[1] for c in string1]].isna().all()
    assert r.iloc[5].filter(like="1.2.").notna().all()


def test_peer_residuals_reject_incomplete_group_mapping() -> None:
    with pytest.raises(ValueError, match="no peer group"):
        peer_residuals(_fleet(5), groups={"1.1.1": "a"})


def test_low_energy_gate_skips_about_a_tenth_of_days_causally() -> None:
    X = _fleet(300)
    gated = peer_residuals(X, low_energy_gate=True).isna().all(axis=1)
    assert 0.05 < gated.mean() < 0.2  # early days, with few days in the trailing window, are gated more often
    altered = X.copy()
    altered.iloc[200:] *= 0.01
    pd.testing.assert_series_equal(
        gated.iloc[:200], peer_residuals(altered, low_energy_gate=True).isna().all(axis=1).iloc[:200]
    )


# ─── Tickets ──────────────────────────────────────────────────────────────────


def test_ticket_rate_counts_runs_and_respects_exclusions() -> None:
    idx = pd.date_range("2021-01-01", periods=6, freq="D")
    alarms = pd.DataFrame({"a": [1, 1, 0, 1, 0, 0], "b": [0, 0, 0, 0, 0, 1]}, index=idx).astype(bool)
    months = 12 / peer.DAYS_PER_MONTH
    assert ticket_rate(alarms) == pytest.approx(100 * 3 / months)
    exclude = pd.DataFrame(False, index=idx, columns=["a", "b"])
    exclude.loc[idx[1], "a"] = True
    assert ticket_rate(alarms, exclude) == pytest.approx(100 * 2 / (11 / peer.DAYS_PER_MONTH))
    per_unit = unit_ticket_rates(alarms)
    assert per_unit["a"] == pytest.approx(100 * 2 / (6 / peer.DAYS_PER_MONTH))
    assert ticket_rate(alarms, pd.DataFrame(True, index=idx, columns=["a", "b"])) == 0.0


# ─── Our method ───────────────────────────────────────────────────────────────


def test_fleet_cusum_detects_a_ten_percent_step_within_days() -> None:
    onset = 250
    X = _fleet(400, deficits={"1.2.5": (onset, 400, 0.10)})
    history, monitor = _split(X, 200)
    alarms = fleet_cusum(history, monitor, budget=1.0, low_energy_gate=False)
    first = int(np.argmax(alarms["1.2.5"].to_numpy()))
    assert alarms["1.2.5"].any()
    assert 0 <= first - (onset - 200) <= 4
    assert alarms["1.2.5"].iloc[first:].all()  # latched while the deficit lasts


def test_fleet_cusum_is_silent_on_clean_noise_at_a_modest_budget() -> None:
    history, monitor = _split(_fleet(500, seed=3), 200)
    alarms = fleet_cusum(history, monitor, budget=1.0)
    assert ticket_rate(alarms) <= 3.0


@pytest.mark.parametrize("params", [{}, {"scale": "daily"}, {"llr": True}, {"scale": "daily", "llr": True}])
def test_calibrate_threshold_hits_the_budget_on_clean_data(params: dict) -> None:
    X = _fleet(720, n_strings=10, per_string=20, seed=4)
    history, monitor = _split(X, 120)
    cal = calibrate_threshold("fleet_cusum", history, budget=5.0, **params)
    assert cal.rate <= 5.0
    assert cal.faulty_share < 0.05
    realised = ticket_rate(fleet_cusum(history, monitor, threshold=cal.threshold, **params))
    assert 0.5 * 5.0 <= realised <= 2 * 5.0


def test_calibrate_threshold_is_robust_to_five_percent_faulty_units() -> None:
    clean = _fleet(720, n_strings=10, per_string=20, seed=5)
    units = clean["Values"].columns
    rng = np.random.default_rng(0)
    deficits = {u: (int(o), int(o) + 30, 0.2) for u, o in zip(units[::20], rng.integers(10, 80, 10), strict=True)}
    faulty = _fleet(720, n_strings=10, per_string=20, seed=5, deficits=deficits)
    h_clean = _scalar(calibrate_threshold("fleet_cusum", clean.iloc[:120], budget=5.0).threshold)
    cal = calibrate_threshold("fleet_cusum", faulty.iloc[:120], budget=5.0)
    h_fleet = _scalar(cal.threshold)
    h_none = _scalar(calibrate_threshold("fleet_cusum", faulty.iloc[:120], budget=5.0, trim="none").threshold)
    h_oracle = _scalar(
        calibrate_threshold(
            "fleet_cusum", faulty.iloc[:120], budget=5.0, trim="oracle", faulty=list(deficits)
        ).threshold
    )
    assert cal.faulty_share == pytest.approx(0.05, abs=0.02)
    assert abs(np.log(h_fleet / h_clean)) < np.log(1.5)
    assert h_none > h_fleet
    assert abs(np.log(h_oracle / h_clean)) < np.log(1.5)
    realised = ticket_rate(fleet_cusum(faulty.iloc[:120], clean.iloc[120:], threshold=cal.threshold))
    assert 0.5 * 5.0 <= realised <= 2 * 5.0


def test_calibration_alternatives() -> None:
    X = _fleet(160, seed=6, deficits={"1.1.1": (20, 60, 0.3)})
    history = X.iloc[:120]
    own = calibrate_threshold("fleet_cusum", history, budget=5.0, trim="own_history")
    assert isinstance(own.threshold, dict) and len(own.threshold) == 36
    assert (unit_ticket_rates(fleet_cusum(history, threshold=own.threshold)) <= 5.0).all()
    nominal = calibrate_threshold("fleet_cusum", history, budget=1.0, trim="nominal_arl0")
    assert isinstance(nominal.threshold, dict) and np.isnan(nominal.rate)
    nominal_llr = calibrate_threshold("fleet_cusum", history, budget=1.0, trim="nominal_arl0", llr=True)
    assert isinstance(nominal_llr.threshold, dict)
    pooled = calibrate_threshold("cusum_pooled", history, budget=1.0, trim="nominal_arl0")
    # Siegmund at kappa = 0.5: ARL0(h = 5) ~ 465; 100 months ~ 3044 days needs a larger h
    assert isinstance(pooled.threshold, float) and 5.0 < pooled.threshold < 10.0
    mask = pd.DataFrame(False, index=history.index, columns=history["Values"].columns)
    mask.loc[mask.index[20:60], "1.1.1"] = True
    oracle_days = calibrate_threshold("fleet_cusum", history, budget=5.0, trim="oracle", faulty=mask)
    assert 0 < oracle_days.trimmed_share < 1 / 36
    assert calibrate_threshold("rule_xy", history, budget=5.0).method == "rule_xy"
    with pytest.raises(ValueError, match="nominal_arl0 needs a CUSUM"):
        calibrate_threshold("rule_xy", history, trim="nominal_arl0")
    with pytest.raises(ValueError, match="oracle"):
        calibrate_threshold("fleet_cusum", history, trim="oracle")
    with pytest.raises(ValueError, match="needs X_history"):
        calibrate_threshold("fleet_cusum")
    with pytest.raises(ValueError, match="unknown method"):
        calibrate_threshold("nope", history)


# ─── Contract of every detector ───────────────────────────────────────────────


@pytest.fixture(scope="module")
def contract_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    X = _fleet(160, n_strings=3, per_string=7, seed=7, deficits={"1.2.3": (100, 160, 0.5), "1.3.1": (90, 160, 0.15)})
    return _split(X, 80)


@pytest.mark.parametrize("name", sorted(PEER_METHODS))
def test_detector_contract_shape_bool_and_causal(contract_split: tuple, name: str) -> None:
    history, monitor = contract_split
    fn = PEER_METHODS[name]
    alarms = fn(history, monitor)
    units = monitor["Values"].columns
    assert alarms.shape == (len(monitor), len(units))
    assert alarms.index.equals(monitor.index) and list(alarms.columns) == list(units)
    assert all(pd.api.types.is_bool_dtype(d) for d in alarms.dtypes)
    in_sample = fn(history)
    assert in_sample.index.equals(history.index)

    cut = 40
    altered = monitor.copy()
    rng = np.random.default_rng(0)
    altered.iloc[cut:] = altered.iloc[cut:] * rng.uniform(0.0, 1.5, altered.iloc[cut:].shape)
    pd.testing.assert_frame_equal(fn(history, altered).iloc[:cut], alarms.iloc[:cut])


@pytest.mark.parametrize("name", sorted(PEER_METHODS))
def test_detector_threshold_is_monotone(contract_split: tuple, name: str) -> None:
    history, monitor = contract_split
    fn = PEER_METHODS[name]
    default = peer._DEFAULT[name]
    low, high = fn(history, monitor, threshold=0.5 * default), fn(history, monitor, threshold=2.0 * default)
    assert high.sum().sum() <= low.sum().sum()


def test_detectors_flag_a_deep_deficit(contract_split: tuple) -> None:
    history, monitor = contract_split
    for name in ("fleet_cusum", "peers_leloux", "rule_xy", "shewhart_ms", "cusum_pooled"):
        assert PEER_METHODS[name](history, monitor)["1.2.3"].iloc[-10:].all(), name


def test_detectors_reject_bad_inputs(contract_split: tuple) -> None:
    history, monitor = contract_split
    with pytest.raises(ValueError, match="must start after"):
        rule_xy(monitor, history)
    with pytest.raises(ValueError, match="threshold has no value"):
        rule_xy(history, monitor, threshold={"1.1.1": 0.2})


def test_per_unit_threshold_matches_scalar(contract_split: tuple) -> None:
    history, monitor = contract_split
    units = monitor["Values"].columns
    per_unit = pd.Series(0.1, index=units)
    pd.testing.assert_frame_equal(rule_xy(history, monitor, threshold=per_unit), rule_xy(history, monitor, 0.1))


def test_knn_chat_wraps_the_fleet_method(contract_split: tuple) -> None:
    history, monitor = contract_split
    raw = PEER_METHODS["knn_chat"](history, monitor, threshold=1.0, n=1, low_energy_gate=False)
    expected, _ = fleet_knn(history, monitor)
    pd.testing.assert_frame_equal(raw, expected, check_names=False)


def test_sign_test_flags_a_unit_below_all_peers() -> None:
    X = _fleet(120, n_strings=1, per_string=40, seed=8, deficits={"1.1.1": (0, 120, 0.3)})
    # Gabel's bound needs T M gamma^2 / (2 (sqrt(M) + 2)^2) > ln((M + 1) / alpha): about 32 valid days here
    alarms = PEER_METHODS["sign_test"](X.iloc[:30], X.iloc[30:], threshold=1.0, window=60, groups="fleet")
    assert alarms["1.1.1"].iloc[-30:].all()
    assert alarms.drop(columns="1.1.1").sum().sum() == 0


# ─── Matched calibration ──────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["fleet_cusum", "rule_xy", "shewhart_ms"])
def test_matched_threshold_reaches_the_budget(name: str) -> None:
    history, monitor = _split(_fleet(400, n_strings=8, per_string=20, seed=9), 100)
    budget = 5.0
    thr = matched_threshold(name, history, monitor, budget)
    assert ticket_rate(PEER_METHODS[name](history, monitor, threshold=thr)) <= budget
    assert ticket_rate(PEER_METHODS[name](history, monitor, threshold=thr * 0.9)) > 0.5 * budget


def test_matched_threshold_excludes_listed_units() -> None:
    X = _fleet(200, seed=10, deficits={"1.1.1": (0, 200, 0.4)})
    with_bad = matched_threshold(rule_xy, X, None, 1.0)
    without = matched_threshold("rule_xy", X, None, 1.0, exclude=["1.1.1"])
    assert without < with_bad


def test_centre_removes_a_static_unit_offset():
    import numpy as np
    import pandas as pd

    from anomalydetection.peer import fleet_cusum

    rng = np.random.default_rng(0)
    idx = pd.date_range("2021-06-01", periods=200, freq="D")
    units = [f"1.1.{i}" for i in range(1, 21)]
    y = 5 * (1 + 0.01 * rng.standard_normal((200, 20)))
    y[:, 0] *= 0.9  # static -10 % level (e.g. mismatch), no change over time
    X = pd.concat({"Values": pd.DataFrame(y, index=idx, columns=units)}, axis=1)
    hist, mon = X.iloc[:60], X.iloc[60:]
    raw = fleet_cusum(hist, mon, threshold=5.0, centre=False, low_energy_gate=False)
    centred = fleet_cusum(hist, mon, threshold=5.0, centre=True, low_energy_gate=False)
    assert raw["1.1.1"].any() and not centred["1.1.1"].any()


def _seasonal_fleet(n_units=60, n_days=300, seed=0):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-06-01", periods=n_days, freq="D")
    season = 5 * (1.2 + np.cos(2 * np.pi * np.arange(n_days) / 365))[:, None]
    noise_scale = np.linspace(0.01, 0.2, n_days)[:, None]  # noise grows 20x, as PV residuals do into winter
    y = season * (1 + noise_scale * rng.standard_normal((n_days, n_units)))
    units = [f"1.1.{i}" for i in range(1, n_units + 1)]
    return pd.concat({"Values": pd.DataFrame(y, index=idx, columns=units)}, axis=1)


def test_conformal_peer_respects_budget_under_seasonal_noise_growth():
    from anomalydetection.peer import conformal_peer, fleet_cusum, ticket_rate

    X = _seasonal_fleet()
    hist, mon = X.iloc[:60], X.iloc[60:]
    rate = ticket_rate(conformal_peer(hist, mon, budget=5.0, low_energy_gate=False))
    assert 0 < rate <= 5.0 * 1.5  # Poisson slack on ~470 unit-months
    # a threshold transferred from the calm burn-in over-alarms in the noisy period
    cusum = ticket_rate(fleet_cusum(hist, mon, budget=5.0, low_energy_gate=False, groups="fleet"))
    assert cusum > 2 * rate


def test_conformal_peer_detects_a_deficit_and_threshold_is_monotone():
    from anomalydetection.peer import conformal_peer

    X = _seasonal_fleet(seed=1)
    X.iloc[150:200, 0] *= 0.5  # 50 % outage on unit 1.1.1
    hist, mon = X.iloc[:60], X.iloc[60:]
    alarms = conformal_peer(hist, mon, budget=5.0, low_energy_gate=False)
    assert alarms["1.1.1"].iloc[90:140].any()
    assert conformal_peer(hist, mon, threshold=6.0, low_energy_gate=False).sum().sum() <= alarms.sum().sum()


def test_conformal_peer_smallest_p_is_one_over_pool():
    # window=1: the lowest of 100 units has p = 1/100 exactly, so it alarms at alpha = 0.01 (the test value is in
    # the pool once; counting it twice would give 2/101 and no alarm)
    from anomalydetection.peer import DAYS_PER_MONTH, conformal_peer

    X = _seasonal_fleet(n_units=100, n_days=80, seed=3)
    X.iloc[70:, 0] *= 0.05
    hist, mon = X.iloc[:60], X.iloc[60:]
    alarms = conformal_peer(hist, mon, budget=0.01 * 100 * DAYS_PER_MONTH, window=1, smooth=1, low_energy_gate=False)
    assert alarms["1.1.1"].iloc[10:].all() and alarms.sum(axis=1).max() <= 1
    restd = conformal_peer(hist, mon, budget=5.0, low_energy_gate=False, restandardise=True)
    assert restd.shape == alarms.shape


def test_robust_sigma_floors_a_degenerate_unit_at_the_fleet_scale():
    import numpy as np
    import pandas as pd

    from anomalydetection.peer import SCALE_FLOOR, _robust_sigma

    rng = np.random.default_rng(0)
    r = pd.DataFrame(0.02 * rng.standard_normal((60, 9)), columns=[f"u{i}" for i in range(9)])
    r["u0"] = 0.0  # the group median itself: MAD 0
    sigma = _robust_sigma(r)
    assert sigma["u0"] == pytest.approx(SCALE_FLOOR * sigma.drop("u0").median(), rel=0.2)


def test_major_run_inside_a_minor_run_is_its_own_ticket(contract_split: tuple) -> None:
    # Arrange: a 30 % loss from monitor day 10, deepened to 70 % from day 25 (minor run 10-, major run 25-)
    history, monitor = contract_split
    monitor = monitor.copy()
    col = ("Values", "1.2.3")
    monitor[col] = monitor["Values"]["1.2.3"].mean()  # flat level, the peers still vary around the median
    level = monitor[col].iloc[0]
    monitor.loc[monitor.index[10:25], col] = 0.7 * level
    monitor.loc[monitor.index[25:], col] = 0.3 * level
    # Act
    tickets = rule_xy_tickets(history, monitor, groups="string")
    union = rule_xy(history, monitor, groups="string")
    # Assert: the union is one run, the two rules are two tickets of that unit, and they overlap
    own = tickets[tickets["unit"] == "1.2.3"].sort_values("open")
    assert len(own) == 2
    assert own["open"].iloc[1] > own["open"].iloc[0] and own["close"].iloc[0] >= own["open"].iloc[1]
    assert union["1.2.3"].iloc[-1] and _runs(union["1.2.3"]) == 1


def _runs(s: pd.Series) -> int:
    return int((s.astype(int).diff().fillna(s.astype(int)) == 1).sum())
