"""The simple fleet rule on tiny inline daily fleets (causality, NaN hold, frozen baseline, rules, hysteresis)."""

import numpy as np
import pandas as pd

from anomalydetection.simple_rule import ramp_masking_bound, simple_rule, simple_rule_episodes

W, N_HIST = 20, 40
N = 5


def _fleet(
    n_days: int = 120,
    n_units: int = 8,
    sigma: float = 0.005,
    seed: int = 0,
    offsets: dict[str, float] | None = None,
    factor: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Units "1.1.k" in one string; y = weather_t * (1 + offset) * factor_t * (1 + noise)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n_days)
    weather = 5.0 + rng.uniform(0, 3, n_days)
    cols = [f"1.1.{k}" for k in range(n_units)]
    y = pd.DataFrame({c: weather * (1 + rng.normal(0, sigma, n_days)) for c in cols}, index=idx)
    for u, off in (offsets or {}).items():
        y[u] = y[u] * (1 + off)
    for u, f in (factor or {}).items():
        y[u] = y[u] * f
    y.columns = pd.MultiIndex.from_product([["Values"], y.columns])
    return y


def _sr(h: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    return simple_rule(h, m, window=W, n=N, d_small=0.05, d_big=0.5)


def _ep(X: pd.DataFrame) -> pd.DataFrame:
    return simple_rule_episodes(X.iloc[:N_HIST], X.iloc[N_HIST:], window=W, n=N, d_small=0.05, d_big=0.5)


def _run(X: pd.DataFrame) -> pd.DataFrame:
    return _sr(X.iloc[:N_HIST], X.iloc[N_HIST:])


def test_simple_rule_clean_fleet_no_alarms() -> None:
    assert not _run(_fleet()).to_numpy().any()


def test_simple_rule_is_causal() -> None:
    f = np.ones(120)
    f[70:] = 0.8
    X = _fleet(factor={"1.1.2": f})
    full = _run(X)
    cut = 90
    part = _sr(X.iloc[:N_HIST], X.iloc[N_HIST:cut])
    pd.testing.assert_frame_equal(full.iloc[: cut - N_HIST], part)
    # changing the future does not change the past
    Y = X.copy()
    Y.iloc[100:, 3] = 0.0
    pd.testing.assert_frame_equal(_run(Y).iloc[: 100 - N_HIST], full.iloc[: 100 - N_HIST].loc[:, _run(Y).columns])


def test_simple_rule_outage_opens_on_day_one() -> None:
    f = np.ones(120)
    f[N_HIST] = 0.3
    X = _fleet(factor={"1.1.4": f})
    out = _run(X)
    assert out["1.1.4"].iloc[0]
    assert out.drop(columns="1.1.4").to_numpy().sum() == 0
    ep = _ep(X)
    assert list(ep["rule"]) == ["outage"]


def test_simple_rule_persistent_step_opens_after_n_days_by_persistent_rule() -> None:
    f = np.ones(120)
    f[60:] = 0.9
    X = _fleet(factor={"1.1.1": f})
    ep = _ep(X)
    row = ep[ep["unit"] == "1.1.1"].iloc[0]
    assert row["rule"] == "persistent"
    # the median of the last 5 valid days crosses the cut on the 3rd faulty valid day (+ gated days)
    assert N // 2 <= (row["open"] - X.index[60]).days <= N // 2 + 2


def test_simple_rule_static_offset_does_not_alarm() -> None:
    X = _fleet(offsets={"1.1.0": -0.3, "1.1.1": -0.2, "1.1.2": 0.25})
    assert not _run(X).to_numpy().any()


def test_simple_rule_nan_day_holds_state() -> None:
    f = np.ones(120)
    f[60:] = 0.85
    X = _fleet(factor={"1.1.1": f})
    X.iloc[80, X.columns.get_loc(("Values", "1.1.1"))] = np.nan
    out = _run(X)["1.1.1"]
    assert out.iloc[79 - N_HIST] and out.iloc[80 - N_HIST] and out.iloc[81 - N_HIST]


def test_simple_rule_baseline_frozen_while_alarmed() -> None:
    f = np.ones(160)
    f[60:] = 0.85  # persistent 15 % loss for 100 days: with an unfrozen baseline of W = 20 it would be absorbed
    X = _fleet(160, factor={"1.1.1": f})
    out = _run(X)["1.1.1"]
    assert out.iloc[(70 - N_HIST) :].all()


def test_simple_rule_hysteresis_close_after_repair() -> None:
    f = np.ones(160)
    f[60:100] = 0.85
    X = _fleet(160, factor={"1.1.1": f})
    out = _run(X)["1.1.1"]
    assert out.loc[X.index[70] : X.index[99]].all()
    assert not out.loc[X.index[110] :].any()
    ep = _ep(X)
    assert len(ep) == 1 and pd.notna(ep["close"].iloc[0])


def test_simple_rule_one_episode_per_open_close() -> None:
    f = np.ones(160)
    f[60:] = 0.85
    X = _fleet(160, factor={"1.1.1": f})
    ep = _ep(X)
    assert len(ep) == 1 and pd.isna(ep["close"].iloc[0])


def test_ramp_masking_bound_matches_rolling_window_formula() -> None:
    assert ramp_masking_bound(0.05, 89) == 2 * 0.05 / 90
