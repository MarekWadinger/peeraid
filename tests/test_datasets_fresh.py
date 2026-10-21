"""Fresh held-out fleets: label rules on tiny fixtures; real-data checks skip when not downloaded.

The real-data checks look at shapes and label counts only (the fleets are held out: no detector runs here).
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from anomalydetection.datasets import (
    EXTERNAL_DIR,
    PVDAQ_DAILY,
    PVDAQ_FRESH,
    PVDAQ_PEAK,
    PVDAQ_SLOTS,
    cubico_fault_labels,
    daily_lit_peak,
    load_pvdaq_fleet,
    pvdaq_fleet_outage_labels,
)
from tests.test_datasets_labels import _assert_contract

# ─── PVDAQ 7333 / 9068 ─────────────────────────────────────────────────────────


@pytest.fixture
def fleet_root(tmp_path: Path) -> Path:
    days = pd.date_range("2021-03-01", periods=30, freq="D", name="date")
    v = pd.DataFrame(80.0, index=days, columns=[f"9068.c1_{i:02d}" for i in range(1, 6)])
    v.iloc[2:4, 0], v.iloc[4, 0] = 0.0, np.nan  # outage 2..3, the NaN day neither flags nor breaks
    v.iloc[5, 0] = 0.0  # ... so day 5 extends it to 2..5
    v.iloc[12] = 4.0  # fleet-dark day: 4 < 10 % of 80 ...
    v.iloc[12, 1] = 0.0  # ... no outage
    v.iloc[20, 2] = 0.5  # 0.5 < 1 % of 80: a one-day outage
    v.iloc[25, 3] = 1.0  # 1.0 >= 0.8: not zero output
    peak, slots = v * 0.1 + 0.0, pd.DataFrame(40, index=days, columns=v.columns)
    slots[v.isna()] = 0
    v.iloc[8:10, 4] = np.nan  # energy NaN on 8, 9 (too few valid slots) ...
    peak.iloc[8:10, 4], slots.iloc[8, 4], slots.iloc[9, 4] = 0.0, 5, 2  # ... 8: 5 zero readings, 9: only 2
    v.iloc[10, 4] = 0.0  # 8 (peak rule) and 10 (energy rule) are one run: day 9 neither flags nor breaks
    d = tmp_path / PVDAQ_FRESH["9068"]
    d.mkdir(parents=True)
    v.to_csv(d / PVDAQ_DAILY)
    peak.to_csv(d / PVDAQ_PEAK)
    slots.to_csv(d / PVDAQ_SLOTS)
    return tmp_path


def test_pvdaq_fleet_outage_labels(fleet_root: Path) -> None:
    r = pvdaq_fleet_outage_labels("9068", root=fleet_root)

    _assert_contract(r)
    assert r.X.equals(load_pvdaq_fleet("9068", root=fleet_root))
    ep = r.episodes
    day = r.X.index
    assert list(zip(ep["unit"], ep["onset"], ep["end"], strict=True)) == [
        ("9068.c1_01", day[2], day[5]),
        ("9068.c1_05", day[8], day[10]),
        ("9068.c1_03", day[20], day[20]),
    ]
    assert (ep["cls"] == "outage").all()
    assert ep["depth"].tolist() == pytest.approx([1.0, 1.0, 1 - 0.5 / 80])
    assert r.lost_energy["9068.c1_01"].iloc[2:6].tolist() == [80.0, 80.0, 0.0, 80.0]
    assert r.lost_energy["9068.c1_05"].iloc[8:11].tolist() == [80.0, 0.0, 80.0]  # day 9: no evidence, no loss
    assert r.lost_energy.sum().sum() == pytest.approx(5 * 80.0 + 79.5)


def test_pvdaq_fleet_outage_labels_min_slots(fleet_root: Path) -> None:
    r = pvdaq_fleet_outage_labels("9068", min_slots=6, root=fleet_root)
    ep = r.episodes[r.episodes["unit"] == "9068.c1_05"]
    assert ep[["onset", "end"]].values.tolist() == [[r.X.index[10], r.X.index[10]]]  # 5 readings no longer count


def test_daily_lit_peak_keeps_sparse_zero_readings() -> None:
    index = pd.date_range("2021-06-01", periods=2 * 96, freq="15min")
    hour, day = index.to_series().dt.hour.to_numpy(), index.to_series().dt.day.to_numpy()
    samples = pd.DataFrame({"a": 0.0, "b": 0.0}, index=index)
    samples.loc[(hour >= 8) & (hour < 16), "a"] = 5.0
    samples.loc[(hour >= 8) & (hour < 16) & (day == 1), "b"] = 4.0
    samples.loc[(hour >= 8) & (hour < 16) & (day == 2), "b"] = np.nan
    samples.loc[(hour == 9) & (day == 2), "b"] = 0.0  # a stopped unit logging 4 zero readings

    peak, slots = daily_lit_peak(samples)

    assert peak["a"].tolist() == [5.0, 5.0] and peak["b"].tolist() == [4.0, 0.0]
    assert slots["a"].tolist() == [32, 32] and slots["b"].tolist() == [32, 4]


def test_pvdaq_fleet_outage_labels_threshold(fleet_root: Path) -> None:
    ep = pvdaq_fleet_outage_labels("9068", zero_share=0.02, root=fleet_root).episodes
    assert "9068.c1_04" in set(ep["unit"])  # 1.0 < 2 % of 80


@pytest.mark.parametrize(("system", "units"), [("7333", 112), ("9068", 24)])
def test_pvdaq_fleet_outage_labels_real(system: Literal["7333", "9068"], units: int) -> None:
    if not (EXTERNAL_DIR / PVDAQ_FRESH[system] / PVDAQ_DAILY).is_file():
        pytest.skip(f"PVDAQ {system} not fetched")
    r = pvdaq_fleet_outage_labels(system)
    _assert_contract(r)
    assert r.X.shape[1] == units and r.X.index.is_monotonic_increasing
    assert (r.X.index[-1] - r.X.index[0]).days > 2 * 365
    assert len(r.episodes) > 0 and (r.episodes["cls"] == "outage").all()


# ─── Penmanshiel / Kelmarsh ────────────────────────────────────────────────────


def _status_row(turbine: str, start: str, end: str, iec: str, status: str = "Stop", service: str = "c") -> dict:
    return {
        "turbine": turbine,
        "Timestamp start": start,
        "Timestamp end": end,
        "Duration": "",
        "Status": status,
        "Code": "1",
        "Message": "m",
        "Comment": "",
        "Service contract category": service,
        "IEC category": iec,
    }


@pytest.fixture
def cubico_root(tmp_path: Path) -> Path:
    times = pd.date_range("2023-01-01", "2023-01-05", freq="10min", inclusive="left")
    scada = []
    for t in ("WT01", "WT02", "WT04"):
        f = pd.DataFrame({"time": times, "turbine": t, "Energy Export (kWh)": 100.0})
        if t == "WT01":
            f.loc[(times >= "2023-01-01 12:00") & (times < "2023-01-03 12:00"), "Energy Export (kWh)"] = 0.0
        if t == "WT04":
            f.loc[times >= "2023-01-04 06:00", "Energy Export (kWh)"] = np.nan  # 25 % of 4 Jan present: NaN
        scada.append(f)
    status = pd.DataFrame(
        [
            _status_row("WT01", "2023-01-01 12:00:00", "2023-01-02 12:00:00", "Forced outage"),
            _status_row("WT01", "2023-01-02 12:30:00", "2023-01-03 12:00:00", "Forced outage"),  # merged: 48 h
            _status_row("WT01", "2023-01-01 12:00:00", "2023-01-01 13:00:00", "Forced outage", "Warning"),
            _status_row("WT02", "2023-01-01 00:00:00", "2023-01-01 10:00:00", "Forced outage"),  # 10 h: too short
            _status_row("WT02", "2023-01-02 00:00:00", "-", "Forced outage"),  # no end: dropped
            _status_row("WT04", "2023-01-01 00:00:00", "2023-01-04 00:00:00", "Scheduled Maintenance"),
            _status_row(
                "WT04", "2023-01-01 00:00:00", "2023-01-03 00:00:00", "Forced outage", service="Remote stop (30)"
            ),
        ]
    )
    parts = tmp_path / "kelmarsh" / "parts"
    parts.mkdir(parents=True)
    pd.concat(scada).to_csv(parts / "Kelmarsh_SCADA_2023_1.scada.csv.gz", index=False)
    status.to_csv(parts / "Kelmarsh_SCADA_2023_1.status.csv.gz", index=False)
    return tmp_path


def test_cubico_fault_labels(cubico_root: Path) -> None:
    r = cubico_fault_labels("kelmarsh", root=cubico_root)

    _assert_contract(r)
    v = r.X["Values"]
    assert v.columns.tolist() == ["kel.WT01", "kel.WT02", "kel.WT04"]
    assert v["kel.WT02"].tolist() == [14400.0] * 4
    assert np.isnan(v.loc["2023-01-04", "kel.WT04"])
    ep = r.episodes
    assert ep[["unit", "cls"]].values.tolist() == [["kel.WT01", "fault"]]
    assert ep[["onset", "end"]].iloc[0].tolist() == [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-03")]
    assert ep["depth"].item() == pytest.approx(47.5 / 48)
    assert r.lost_energy["kel.WT01"].tolist() == [7200.0, 14400.0, 7200.0, 0.0]


def test_cubico_fault_labels_thresholds(cubico_root: Path) -> None:
    short = cubico_fault_labels("kelmarsh", min_hours=8, root=cubico_root).episodes
    assert sorted(short["unit"]) == ["kel.WT01", "kel.WT02"]
    split = cubico_fault_labels("kelmarsh", merge_hours=0.25, root=cubico_root).episodes
    assert len(split) == 1 and split["onset"].item() == pd.Timestamp("2023-01-01")  # two 24 h runs share 2 Jan
    remote = cubico_fault_labels("kelmarsh", exclude_service=(), root=cubico_root).episodes
    assert sorted(remote["unit"]) == ["kel.WT01", "kel.WT04"]  # the 48 h remote stop counts once not excluded
    with pytest.raises(FileNotFoundError):
        cubico_fault_labels("kelmarsh", years=[2016], root=cubico_root)


@pytest.mark.parametrize(("farm", "units"), [("penmanshiel", 14), ("kelmarsh", 6)])
def test_cubico_fault_labels_real(farm: Literal["penmanshiel", "kelmarsh"], units: int) -> None:
    if not (EXTERNAL_DIR / farm / "SOURCE.json").is_file():
        pytest.skip(f"{farm} not fetched")
    r = cubico_fault_labels(farm)
    _assert_contract(r)
    assert r.X.shape[1] == units and (r.X.index[-1] - r.X.index[0]).days > 2 * 365
    assert len(r.episodes) > 0 and (r.episodes["cls"] == "fault").all()
