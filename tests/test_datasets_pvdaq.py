"""PVDAQ loaders: integration and QA on tiny fixtures; real-data checks skip when not downloaded."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalydetection.datasets import (
    EXTERNAL_DIR,
    PVDAQ_2107_RAW,
    PVDAQ_DAILY,
    PVDAQ_DIR,
    daily_energy,
    load_pvdaq_2107,
    load_pvdaq_9069,
    pvdaq_2107_daily,
)
from anomalydetection.peer import peer_residuals

DAY = pd.date_range("2020-06-01", periods=288, freq="5min")  # one day at 5 min


def test_daily_energy_integrates_constant_power() -> None:
    samples = pd.DataFrame({"a": 2.0, "b": 0.0}, index=DAY.append(DAY + pd.Timedelta("1D")))

    energy = daily_energy(samples)

    assert energy.index.name == "date"
    assert energy["a"].tolist() == [48.0, 48.0]  # 2 kW x 24 h
    assert energy["b"].tolist() == [0.0, 0.0]  # zeros are an outage, not missing


def test_daily_energy_slot_grid_handles_mixed_cadence() -> None:
    # first half of the day at 5 min, second half at 15 min: both count 1 kW x 12 h
    index = DAY[:144].append(pd.date_range("2020-06-01 12:00", periods=48, freq="15min"))
    energy = daily_energy(pd.DataFrame({"a": 1.0}, index=index))

    assert energy["a"].item() == pytest.approx(24.0)


def test_daily_energy_marks_days_below_min_valid() -> None:
    samples = pd.DataFrame({"a": 1.0, "b": 1.0}, index=DAY)
    samples.loc[DAY[120:192], "a"] = np.nan  # 6 h missing in a lit 24-h day -> 75 % valid
    samples.loc[DAY[:36], "b"] = -0.5  # negative counts as 0, still valid

    energy = daily_energy(samples)

    assert np.isnan(energy["a"].item())
    assert energy["b"].item() == pytest.approx(21.0)
    assert daily_energy(samples, min_valid=0.7)["a"].item() == pytest.approx(18.0)  # missing slots add 0


def test_daily_energy_masks_stuck_nonzero_runs() -> None:
    index = pd.date_range("2020-06-01", periods=96, freq="15min")
    current = np.zeros(96)
    current[40:50] = np.arange(1, 11)  # varying daytime current, 10 slots
    current[76:96] = 10.27  # frozen after sunset
    samples = pd.DataFrame({"a": current, "b": np.r_[current[:76], np.zeros(20)]}, index=index)

    energy = daily_energy(samples, stuck_samples=4)

    assert energy["a"].item() == pytest.approx(55 * 0.25)  # the frozen night slots are dropped
    assert energy["b"].item() == pytest.approx(55 * 0.25)  # a long zero run is kept
    assert daily_energy(samples)["a"].item() == pytest.approx((55 + 20 * 10.27) * 0.25)  # no QA


def test_daily_energy_daytime_freeze_invalidates_the_day() -> None:
    index = pd.date_range("2020-06-01", periods=96, freq="15min")
    current = np.zeros(96)
    current[30:70] = np.r_[np.arange(1, 11), np.full(20, 5.0), np.arange(10, 0, -1)]  # 20 of 40 lit slots frozen
    samples = pd.DataFrame({"a": current, "b": current + np.r_[np.zeros(30), np.linspace(0, 1, 40), np.zeros(26)]})
    samples.index = index

    energy = daily_energy(samples, stuck_samples=4)

    assert np.isnan(energy["a"].item())  # 20 / 40 valid
    assert energy["b"].notna().all()


def test_daily_energy_ignores_unlogged_nights_and_keeps_dead_units() -> None:
    # daylight-only logging (rows 06:00-18:00); unit "b" is dead while "a" produces
    index = pd.date_range("2020-06-01 06:00", "2020-06-01 17:55", freq="5min")
    samples = pd.DataFrame({"a": np.sin(np.linspace(0, np.pi, len(index))), "b": 0.0}, index=index)
    samples.loc[index[60:66], "a"] = np.nan  # a 30-min gap at noon (2 of 48 slots)

    energy = daily_energy(samples)

    assert energy["a"].notna().all() and energy["b"].item() == 0.0
    assert np.isnan(daily_energy(samples, min_valid=0.99)["a"].item())
    assert daily_energy(samples.assign(a=0.0)).isna().all().all()  # nothing lit: no information


def _write_2107(raw: Path) -> None:
    def frame(index: pd.DatetimeIndex, power: float, typo: bool) -> pd.DataFrame:
        cols = {}
        for k in (1, 2):
            tag = "iinv" if typo and k == 2 else "inv"
            cols[f"inv_{k:02d}_dc_current_inv_{k}0"] = 9.9  # other channels are ignored
            cols[f"inv_{k:02d}_ac_power_{tag}_{k}1"] = power * k
        return pd.DataFrame(cols, index=index.rename("measured_on"))

    raw.mkdir(parents=True)
    day1, day2 = DAY, DAY + pd.Timedelta("1D")
    frame(day1, 1.0, typo=True).to_csv(raw / PVDAQ_2107_RAW[0])
    frame(day2, 1.0, typo=False).to_csv(raw / PVDAQ_2107_RAW[1])
    frame(day2.append(day2 + pd.Timedelta("1D")), 2.0, typo=False).to_csv(raw / PVDAQ_2107_RAW[2])  # overlaps day 2


def test_pvdaq_2107_daily_reads_ac_power_and_keeps_newest(tmp_path: Path) -> None:
    _write_2107(tmp_path / "raw")

    daily = pvdaq_2107_daily(tmp_path / "raw")

    assert daily.columns.tolist() == ["2107.inv01", "2107.inv02"]  # "iinv" typo column still matched
    assert daily["2107.inv01"].tolist() == [24.0, 48.0, 48.0]  # day 2 from the newest file
    assert daily["2107.inv02"].tolist() == [48.0, 96.0, 96.0]


def _write_daily(root: Path, system: str, units: list[str]) -> pd.DataFrame:
    index = pd.date_range("2020-06-01", periods=4, freq="D", name="date")
    daily = pd.DataFrame(np.arange(4 * len(units), dtype=float).reshape(4, -1) + 1, index=index, columns=units)
    daily.iloc[1, 0] = np.nan
    (root / PVDAQ_DIR / system).mkdir(parents=True)
    daily.to_csv(root / PVDAQ_DIR / system / PVDAQ_DAILY)
    return daily


def test_load_pvdaq_2107_target_layout(tmp_path: Path) -> None:
    daily = _write_daily(tmp_path, "2107", ["2107.inv01", "2107.inv02", "2107.inv03"])

    x = load_pvdaq_2107(root=tmp_path)

    assert x.columns.tolist() == [("Values", u) for u in daily.columns]
    pd.testing.assert_frame_equal(x["Values"], daily, check_names=False, check_freq=False)
    assert peer_residuals(x).columns.tolist() == daily.columns.tolist()  # one group "2107"


def test_load_pvdaq_9069_keeps_string_names_and_groups_by_combiner(tmp_path: Path) -> None:
    _write_daily(tmp_path, "9069", ["01.01.01", "01.01.02", "04.02.10"])

    x = load_pvdaq_9069(root=tmp_path)

    assert x.columns.get_level_values(1).tolist() == ["01.01.01", "01.01.02", "04.02.10"]  # not parsed as numbers
    r = peer_residuals(x)  # 04.02.10 is alone in its combiner -> residual 0
    assert r["04.02.10"].dropna().eq(0).all()
    assert r["01.01.01"].iloc[0] == pytest.approx(1 / 1.5 - 1)  # 1 vs the median of its combiner (1, 2)


def _skip_unless(system: str):
    path = EXTERNAL_DIR / PVDAQ_DIR / system / PVDAQ_DAILY
    return pytest.mark.skipif(not path.is_file(), reason=f"PVDAQ {system} not fetched (scripts/fetch_pvdaq.py)")


@_skip_unless("2107")
def test_load_pvdaq_2107_real() -> None:
    x = load_pvdaq_2107()
    assert x.shape[1] == 24
    assert x.index.is_monotonic_increasing and x.index.min() >= pd.Timestamp("2017-11-01")
    assert (x.min() >= 0).all()  # NaN skipped
    assert x.median().between(0, 27.6 * 24).all()  # below the inverters' AC limit x 24 h


@_skip_unless("9069")
def test_load_pvdaq_9069_real() -> None:
    x = load_pvdaq_9069()
    units = x.columns.get_level_values(1)
    assert units.str.fullmatch(r"\d\d\.\d\d\.\d\d").all()
    assert units.str.rsplit(".", n=1).str[0].nunique() >= 2  # several combiner groups
    assert (x.min() >= 0).all()  # NaN skipped
