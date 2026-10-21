"""Public-dataset loaders: parsing logic on tiny fixture files; real-data checks skip when not downloaded."""

import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from anomalydetection import datasets
from anomalydetection.datasets import CARE_ZIP, EXTERNAL_DIR, SMD_MACHINES, load_care, load_smd

N_FEATURES = 3


def _write_smd(root: Path, machines: list[str]) -> None:
    for k, machine in enumerate(machines):
        n_train, n_test = 6 + k, 5 + k  # unequal lengths across machines, like the real set
        for split, n in (("train", n_train), ("test", n_test)):
            rows = np.arange(n * N_FEATURES).reshape(n, N_FEATURES) + 100 * k
            (root / "smd" / split).mkdir(parents=True, exist_ok=True)
            np.savetxt(root / "smd" / split / f"{machine}.txt", rows, delimiter=",", fmt="%.1f")
        (root / "smd" / "test_label").mkdir(parents=True, exist_ok=True)
        labels = (np.arange(n_test) == k % n_test).astype(int)  # one anomaly at step k
        np.savetxt(root / "smd" / "test_label" / f"{machine}.txt", labels, fmt="%d")


@pytest.fixture
def smd_root(tmp_path: Path) -> Path:
    _write_smd(tmp_path, [m for m in SMD_MACHINES if m.startswith("machine-1-")])
    return tmp_path


def test_smd_machines_are_28_in_three_groups() -> None:
    assert len(SMD_MACHINES) == 28
    assert [sum(m.split("-")[1] == g for m in SMD_MACHINES) for g in "123"] == [8, 9, 11]


def test_load_smd_fleet_layout(smd_root: Path) -> None:
    x_train, x_test, y_test = load_smd(1, root=smd_root)

    units = [f"machine-1-{i}" for i in range(1, 9)]
    assert x_test.columns.get_level_values(-1).unique().tolist() == units
    assert x_test.columns.get_level_values(0).unique().tolist() == ["m0", "m1", "m2"]
    assert y_test.columns.tolist() == units
    assert y_test.dtypes.eq(bool).all()
    assert x_train.shape == (6, 3 * 8) and x_test.shape == (5, 3 * 8)  # shortest machine
    assert x_test.index.equals(y_test.index)
    assert x_test.index[0] - x_train.index[-1] == pd.Timedelta("1min")  # test follows train


def test_load_smd_cuts_train_suffix_and_test_prefix(smd_root: Path) -> None:
    x_train, x_test, y_test = load_smd(1, root=smd_root)

    last = x_train.xs("machine-1-8", level=-1, axis=1)  # 13 train rows, keeps the last 6
    assert last.iloc[-1, 0] == 700 + (13 - 1) * N_FEATURES
    first = x_test.xs("machine-1-8", level=-1, axis=1)  # keeps the first 5 test rows
    assert first.iloc[0, 0] == 700
    assert y_test["machine-1-2"].tolist() == [False, True, False, False, False]
    assert not y_test["machine-1-8"].any()  # its anomaly (step 7) falls in the cut tail


def test_load_smd_missing_group_files(smd_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_smd(2, root=smd_root)


@pytest.mark.skipif(
    not (EXTERNAL_DIR / "smd" / "SOURCE.json").is_file(), reason="SMD not downloaded (scripts/fetch_smd.py)"
)
def test_load_smd_real_contamination_range() -> None:
    _, x_test, y_test = load_smd()
    c = y_test.mean()
    assert x_test.shape == (23687, 38 * 28)  # cut to the shortest machine (machine-3-4)
    assert c.max() == pytest.approx(0.1565, abs=1e-4)  # machine-1-6, as in the full-length labels
    assert c.min() == pytest.approx(0.0028, abs=1e-4)  # machine-3-11; 0.69 % before the cut


CARE_EVENTS = """asset;event_id;event_label;event_start;event_start_id;event_end;event_end_id;event_description
0;1;anomaly;2023-01-01 00:20:00;2;2023-01-01 00:30:00;3;Gearbox failure
0;2;normal;2023-01-01 00:40:00;4;2023-01-01 00:50:00;5;
5;3;normal;2023-01-01 00:10:00;1;2023-01-01 00:20:00;2;
"""


def _care_window(asset: int, start: int, status: list[int]) -> str:
    header = "time_stamp;asset_id;id;train_test;status_type_id;sensor_0_avg;sensor_0_max;power_1_avg"
    rows = [
        f"2023-01-01 00:{10 * (start + i):02d}:00;{asset};{i};train;{s};{start + i}.0;99.0;{asset}.5"
        for i, s in enumerate(status)
    ]
    return "\n".join([header, *rows]) + "\n"


@pytest.fixture
def care_root(tmp_path: Path) -> Path:
    # turbine 0: two overlapping windows (steps 0-3 and 2-5); turbine 5: steps 1-2 only
    prefix = "CARE_To_Compare/Wind Farm A/"
    (tmp_path / CARE_ZIP).parent.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / CARE_ZIP, "w") as archive:
        archive.writestr(prefix + "event_info.csv", CARE_EVENTS)
        archive.writestr(prefix + "datasets/1.csv", _care_window(0, 0, [0, 2, 4, 0]))
        archive.writestr(prefix + "datasets/2.csv", _care_window(0, 2, [4, 5, 1, 0]))
        archive.writestr(prefix + "datasets/3.csv", _care_window(5, 1, [3, 0]))
    return tmp_path


def test_load_care_links_windows_per_turbine(care_root: Path) -> None:
    x, y = load_care("A", root=care_root)

    assert x.index.is_monotonic_increasing and len(x) == 6  # union of the turbine-0 windows
    assert x.columns.get_level_values(0).unique().tolist() == ["sensor_0_avg", "power_1_avg"]  # avg only
    assert y.columns.tolist() == ["turbine-0", "turbine-5"]
    assert x[("sensor_0_avg", "turbine-0")].tolist() == [0, 1, 2, 3, 4, 5]
    assert x[("sensor_0_avg", "turbine-5")].isna().tolist() == [True, False, False, True, True, True]
    assert y["turbine-0"].tolist() == [False, False, True, True, False, False]  # anomaly event 00:20-00:30
    assert not y["turbine-5"].any()


def test_load_care_status_labels(care_root: Path) -> None:
    _, y = load_care("A", label="status", root=care_root)

    assert y.dtypes.eq(bool).all()
    # 0/2 normal, others abnormal; step 3 is normal in window 1 but "other" (5) in window 2 -> abnormal
    assert y["turbine-0"].tolist() == [False, False, True, True, True, False]
    assert y["turbine-5"].tolist() == [False, True, False, False, False, False]  # no data -> False


def test_load_care_moves_windows_onto_the_farm_clock(care_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(datasets._CARE_SHIFT, "A", {1: "10min"})  # window 1 and its anomaly event move +10 min
    monkeypatch.setitem(datasets._CARE_OFF_CLOCK, "A", {2})  # turbine 0's second window is dropped

    x, y = load_care("A", root=care_root)

    assert x.index.tolist() == list(pd.date_range("2023-01-01 00:10", periods=4, freq="10min"))
    assert x[("sensor_0_avg", "turbine-0")].tolist() == [0, 1, 2, 3]
    assert x[("sensor_0_avg", "turbine-5")].tolist()[:2] == [1, 2]  # unshifted, 00:10 and 00:20
    assert y["turbine-0"].tolist() == [False, False, True, True]  # event 00:20-00:30 is now 00:30-00:40


@pytest.mark.parametrize(
    ("features", "expected"),
    [("all", ["sensor_0_avg", "sensor_0_max", "power_1_avg"]), (["power_1_avg"], ["power_1_avg"])],
)
def test_load_care_feature_selection(
    care_root: Path, features: Literal["all"] | list[str], expected: list[str]
) -> None:
    x, _ = load_care("A", features=features, root=care_root)
    assert x.columns.get_level_values(0).unique().tolist() == expected


@pytest.mark.skipif(
    not (EXTERNAL_DIR / "care" / "SOURCE.json").is_file(), reason="CARE not downloaded (scripts/fetch_care.py)"
)
def test_load_care_real_farm_a() -> None:
    x, y = load_care("A")
    assert y.shape[1] == 5 and y.columns.equals(x.columns.get_level_values(-1).unique())
    assert 0 < y.to_numpy().mean() < 0.5
