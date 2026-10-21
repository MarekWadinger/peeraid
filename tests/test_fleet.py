import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.fleet import Fleet, PVFault, SyntheticFault, inject_pv_faults, make_synthetic_fleet, split_time


@pytest.fixture(scope="module")
def pv() -> pd.DataFrame:
    return json_to_df("data/se_daily.json")


def test_synthetic_fleet_has_shared_layout() -> None:
    fleet = make_synthetic_fleet(n_units=5, n_steps=100, n_features=3)
    assert fleet.X.shape == (100, 15)
    assert list(fleet.X.columns.get_level_values(0).unique()) == ["x0", "x1", "x2"]
    assert list(fleet.y.columns) == ["u000", "u001", "u002", "u003", "u004"]
    assert (fleet.X.index[1] - fleet.X.index[0]) == pd.Timedelta(hours=1)
    assert fleet.c.index.equals(fleet.y.columns)


def test_synthetic_fleet_is_deterministic_by_seed() -> None:
    a, b, c = make_synthetic_fleet(seed=1), make_synthetic_fleet(seed=1), make_synthetic_fleet(seed=2)
    pd.testing.assert_frame_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.y, b.y)
    assert not a.X.equals(c.X)


def test_synthetic_contamination_is_realised_exactly() -> None:
    fleet = make_synthetic_fleet(n_steps=1000, faulty_unit_share=0.2)
    counts = fleet.y.sum()
    assert np.allclose(fleet.c, counts / 1000)
    heavy = fleet.c >= 0.2
    assert heavy.sum() == 10  # 20 % of 50 units
    assert fleet.c[~heavy].between(0.005, 0.15).all()
    assert fleet.c[heavy].between(0.2, 0.4).all()


def test_heavy_units_are_noisier() -> None:
    fleet = make_synthetic_fleet(faulty_unit_share=0.2, c_range=(0.0, 0.0), heavy_c_range=(0.0, 0.0))
    resid = fleet.X["x0"].sub(fleet.X["x0"].median(axis=1), axis=0).std()
    noisy = resid > 2 * resid.median()
    assert noisy.sum() == 10
    assert not fleet.y.to_numpy().any()


def test_zero_low_bound_gives_fault_free_units() -> None:
    fleet = make_synthetic_fleet(c_range=(0.0, 0.05), faulty_unit_share=0.0)
    assert (fleet.c == 0).sum() > 0
    assert fleet.c.max() <= 0.05


@pytest.mark.parametrize("kind", ["spike", "step", "drift", "intermittent"])
def test_each_fault_kind_shifts_labelled_samples(kind: SyntheticFault) -> None:
    fleet = make_synthetic_fleet(n_units=10, fault_kinds=(kind,), c_range=(0.1, 0.1), faulty_unit_share=0.0)
    resid = fleet.X["x0"] - fleet.X["x0"].median(axis=1).to_numpy()[:, None]
    assert resid.abs().to_numpy()[fleet.y.to_numpy()].mean() > 2 * resid.abs().to_numpy()[~fleet.y.to_numpy()].mean()
    assert np.allclose(fleet.c, 0.1)


def test_half_contamination_of_spikes_fits() -> None:
    fleet = make_synthetic_fleet(
        n_units=4, n_steps=101, fault_kinds=("spike",), heavy_c_range=(0.5, 0.5), faulty_unit_share=1.0
    )
    assert (fleet.y.sum() == round(0.5 * 101)).all()


def test_common_events_shift_all_units_and_stay_unlabelled() -> None:
    base = make_synthetic_fleet(common_events=0, seed=3)
    events = make_synthetic_fleet(common_events=2, seed=3)
    pd.testing.assert_frame_equal(base.y, events.y)
    diff = events.X - base.X
    shifted = (diff.abs() > 0).all(axis=1)
    assert shifted.sum() >= 12
    assert np.allclose(diff[shifted].std(axis=1), 0)  # same shift for every unit at a given time


def test_heterogeneity_spreads_units() -> None:
    spread = [make_synthetic_fleet(heterogeneity=h).X["x0"].mean().std() for h in (0.0, 1.0)]
    assert spread[1] > 5 * spread[0]


@pytest.mark.parametrize(
    "kwargs",
    [{"c_range": (0.2, 0.1)}, {"heavy_c_range": (0.4, 0.3)}],
)
def test_inverted_ranges_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="low > high"):
        make_synthetic_fleet(**kwargs)


@pytest.mark.parametrize("kwargs", [{"c_range": (0.0, 0.6)}, {"fault_kinds": ()}, {"fault_kinds": ("bogus",)}])
def test_invalid_arguments_rejected(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        make_synthetic_fleet(**kwargs)


def test_fleet_rejects_inconsistent_layout() -> None:
    fleet = make_synthetic_fleet(n_units=3, n_steps=20)
    with pytest.raises(ValidationError, match="share the time index"):
        Fleet(X=fleet.X, y=fleet.y.iloc[1:])
    with pytest.raises(ValidationError, match="same order"):
        Fleet(X=fleet.X, y=fleet.y[fleet.y.columns[::-1]])
    with pytest.raises(ValidationError, match="boolean"):
        Fleet(X=fleet.X, y=fleet.y.astype(int))
    with pytest.raises(ValidationError, match="MultiIndex"):
        Fleet(X=fleet.X["x0"], y=fleet.y)
    with pytest.raises(ValidationError, match="DatetimeIndex"):
        Fleet(X=fleet.X.iloc[::-1], y=fleet.y.iloc[::-1])
    with pytest.raises(ValidationError, match="extra"):
        Fleet.model_validate({"X": fleet.X, "y": fleet.y, "c": fleet.c})


def test_pv_without_faults_is_unchanged(pv: pd.DataFrame) -> None:
    fleet = inject_pv_faults(pv, unit_share=0.0)
    pd.testing.assert_frame_equal(fleet.X, pv)  # recomputed yields reproduce json_to_df exactly
    assert not fleet.y.to_numpy().any()
    assert fleet.y.columns.equals(pv["Values"].columns)


def test_pv_faults_are_labelled_by_loss(pv: pd.DataFrame) -> None:
    fleet = inject_pv_faults(pv, seed=1)
    loss = 1 - fleet.X["Values"] / pv["Values"]
    assert (loss.to_numpy() >= -1e-12).all()
    faulty_units = (loss > 0).any()
    assert faulty_units.sum() == round(0.2 * 152)
    np.testing.assert_array_equal(fleet.y.to_numpy(), loss.to_numpy() >= 0.03 - 1e-12)
    assert fleet.c.max() <= 0.5
    assert (fleet.c[~faulty_units] == 0).all()


def test_pv_yields_follow_modified_energy(pv: pd.DataFrame) -> None:
    fleet = inject_pv_faults(pv, kinds=("step",), unit_share=0.05)
    unit = fleet.c.idxmax()
    string = [u for u in map(str, fleet.y.columns) if u.rsplit(".", 1)[0] == str(unit).rsplit(".", 1)[0]]
    energy = fleet.X["Values"][string]
    expected = energy.div(energy.sum(axis=1), axis=0) * 10 * len(string)
    pd.testing.assert_frame_equal(fleet.X["Yields"][string], expected)
    sibling = next(u for u in string if fleet.c[u] == 0)
    assert (fleet.X["Yields"][sibling] >= pv["Yields"][sibling] - 1e-12).all()
    assert (fleet.X["Yields"][sibling] > pv["Yields"][sibling]).any()


@pytest.mark.parametrize("kind", ["step", "soiling", "shading"])
def test_each_pv_fault_kind(pv: pd.DataFrame, kind: PVFault) -> None:
    fleet = inject_pv_faults(pv, kinds=(kind,), severity=(0.1, 0.2))
    assert 0 < fleet.c.max() <= 0.5
    assert int((fleet.c > 0).sum()) <= round(0.2 * 152)


def test_pv_energy_only_and_bad_input(pv: pd.DataFrame) -> None:
    fleet = inject_pv_faults(pv[["Values"]])
    assert list(fleet.X.columns.get_level_values(0).unique()) == ["Values"]
    with pytest.raises(ValueError, match="Values"):
        inject_pv_faults(pv[["Yields"]])
    with pytest.raises(ValueError, match="low > high"):
        inject_pv_faults(pv, severity=(0.3, 0.1))


def test_split_time_is_chronological() -> None:
    fleet = make_synthetic_fleet(n_steps=100)
    train, test = split_time(fleet, train_frac=0.6)
    assert len(train.X) == 60 and len(test.X) == 40
    assert train.X.index.max() < test.X.index.min()
    assert np.allclose(train.c * 60 + test.c * 40, fleet.c * 100)
    with pytest.raises(ValueError, match="empty split"):
        split_time(make_synthetic_fleet(n_steps=10), train_frac=0.05)


def test_clean_share_gives_majority_clean_fleet():
    fleet = make_synthetic_fleet(n_units=100, n_steps=200, faulty_unit_share=0.0, clean_share=0.8, seed=1)
    assert 0.65 < (fleet.c == 0).mean() < 0.95
