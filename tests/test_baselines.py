"""Contract and behaviour of the benchmark baselines on tiny inline synthetic fleets."""

import numpy as np
import pandas as pd
import pytest

from anomalydetection.baselines import METHODS, _knee_flags, oracle, pythresh

N_UNITS = 20


def _fleet(n_steps: int, faulty: dict[int, float], seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fleet (time × (feature, unit)) with a common signal; unit u gets downward faults at rate faulty[u]."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_steps, freq="h", name="time")
    units = [f"u{i:02d}" for i in range(N_UNITS)]
    common = rng.normal(size=(n_steps, 1))
    x0 = common + 0.1 * rng.normal(size=(n_steps, N_UNITS))
    x1 = 0.5 * common + 0.1 * rng.normal(size=(n_steps, N_UNITS))
    y = np.zeros((n_steps, N_UNITS), dtype=bool)
    for u, rate in faulty.items():
        y[:, u] = rng.random(n_steps) < rate
        x0[y[:, u], u] -= 2.0
    X = pd.concat({"x0": pd.DataFrame(x0, idx, units), "x1": pd.DataFrame(x1, idx, units)}, axis=1)
    X.columns.names = ["feature", "unit"]
    return X, pd.DataFrame(y, idx, units)


@pytest.fixture(scope="module")
def split() -> dict:
    X, y = _fleet(200, {0: 0.1, 1: 0.2})
    return {"train": X.iloc[:120], "test": X.iloc[120:], "c": y.iloc[:120].mean(), "y_test": y.iloc[120:]}


@pytest.mark.parametrize("name", sorted(METHODS))
def test_method_returns_time_by_unit_alarms_and_scores(split: dict, name: str) -> None:
    params = {"c": split["c"]} if name == "oracle" else {}
    alarms, scores = METHODS[name](split["train"], split["test"], **params)
    units = split["test"].columns.get_level_values(-1).unique()
    for out in (alarms, scores):
        assert out.shape == (len(split["test"]), N_UNITS)
        assert out.index.equals(split["test"].index)
        assert list(out.columns) == list(units)
    assert all(pd.api.types.is_bool_dtype(d) for d in alarms.dtypes)
    assert all(pd.api.types.is_float_dtype(d) for d in scores.dtypes) and np.isfinite(scores.to_numpy()).all()


def test_oracle_flags_about_c_times_n_on_train_like_data() -> None:
    train, _ = _fleet(600, {}, seed=1)
    test, _ = _fleet(600, {}, seed=2)  # same distribution, fresh draw
    c = pd.Series(np.linspace(0.02, 0.2, N_UNITS), index=train.columns.get_level_values(-1).unique())
    alarms, _ = oracle(train, test, c)
    assert np.abs(alarms.mean() - c).mean() < 0.03  # flagged share ≈ c_i, i.e. ≈ c_i·n alarms per unit
    assert np.corrcoef(alarms.mean(), c)[0, 1] > 0.9


def test_oracle_needs_every_unit(split: dict) -> None:
    with pytest.raises(ValueError, match="missing"):
        oracle(split["train"], split["test"], split["c"].iloc[:-1])


@pytest.mark.parametrize("name", ["hampel", "three_sigma", "peer_z", "zhao2019"])
def test_cross_unit_rules_flag_the_outlier_unit(name: str) -> None:
    X, y = _fleet(150, {3: 0.3}, seed=3)
    alarms, scores = METHODS[name](X.iloc[:100], X.iloc[100:])
    faulty = alarms["u03"][y["u03"].iloc[100:]]
    assert faulty.mean() > 0.8
    assert alarms.drop(columns="u03").to_numpy().mean() < 0.05
    assert scores["u03"].mean() > scores.drop(columns="u03").to_numpy().mean()


def test_pythresh_with_nothing_flagged_raises_no_alarms(split: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from anomalydetection import baselines

    class _Never:
        def eval(self, decision: np.ndarray) -> np.ndarray:
            return np.zeros(len(decision), dtype=int)

    monkeypatch.setitem(baselines._THRESHOLDERS, "mad", _Never)
    alarms, _ = pythresh(split["train"], split["test"], thresholder="mad")
    assert not alarms.to_numpy().any()


def test_knee_flags_the_high_lai_group() -> None:
    lai = np.r_[np.linspace(0.0, 0.02, 30), [0.5, 0.55, 0.6]]
    assert _knee_flags(lai, 20, 0).nonzero()[0].tolist() == [30, 31, 32]
    assert not _knee_flags(np.zeros(10), 20, 0).any()  # one distinct LAI: nothing to split


def test_v2021_runs_the_tagged_code_with_unique_units(split: dict) -> None:
    from anomalydetection.baselines import _load_v2021

    alarms, scores = METHODS["v2021"](split["train"], split["test"])
    assert alarms.shape == scores.shape == (len(split["test"]), N_UNITS)
    assert scores.columns.is_unique
    assert _load_v2021() is _load_v2021()  # loaded once per process
