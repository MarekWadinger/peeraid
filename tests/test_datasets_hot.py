"""Hill of Towie loader: daily peer ratio and events on a tiny 4-turbine fixture; real-data checks skip without data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from anomalydetection.datasets import EXTERNAL_DIR, HOT_DIR, load_hill_of_towie, load_hill_of_towie_alarms
from anomalydetection.episodes import EPISODE_COLUMNS

DAY1, DAY2, DAY3 = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-03")
POWER = {1: 1000.0, 2: 1100.0, 3: 1200.0, 4: 1100.0}  # turbine number -> constant power (kW)


def _scada() -> pd.DataFrame:
    # period ends 2023-01-01 00:00 (start in 2022, trimmed) .. 2023-01-04 00:00, four turbines
    stamps = pd.date_range("2023-01-01 00:00", "2023-01-04 00:00", freq="10min")
    rows = []
    for t, p in POWER.items():
        frame = pd.DataFrame({"TimeStamp": stamps, "StationId": 2304509 + t, "wtc_ActPower_mean": p})
        frame["wtc_PowerRef_endvalue"] = 2300.0
        frame["wtc_AcWindSp_mean"] = 8.0
        frame["wtc_ScReToOp_timeon"] = 600.0
        for cause in ("Tur", "Grd", "Env", "Com"):
            frame[f"wtc_Sc{cause}Sto_timeon"] = 0.0
        start = frame["TimeStamp"] - pd.Timedelta("10min")
        if t == 1:  # down (turbine error) for 30 h from day 2 00:00
            down = (start >= DAY2) & (start < DAY2 + pd.Timedelta("30h"))
            frame.loc[down, ["wtc_ScReToOp_timeon", "wtc_ScTurSto_timeon"]] = [0.0, 600.0]
        if t == 2:  # 2 h commanded stop on day 1 (too short for an episode); binding 1100 kW limit on day 3
            stop = (start >= DAY1 + pd.Timedelta("10h")) & (start < DAY1 + pd.Timedelta("12h"))
            frame.loc[stop, ["wtc_ScReToOp_timeon", "wtc_ScComSto_timeon"]] = [0.0, 600.0]
            frame.loc[start.dt.normalize() == DAY3, "wtc_PowerRef_endvalue"] = 1100.0
        if t == 3:  # 1500 kW limit on day 2, well above the unlimited peers' 1100 kW, so not binding
            frame.loc[start.dt.normalize() == DAY2, "wtc_PowerRef_endvalue"] = 1500.0
        rows.append(frame)
    out = pd.concat(rows)
    out["TimeStamp"] = out["TimeStamp"].astype(str).str.replace("2023-01-02 00:00:00", "2023-01-02")  # as in 2024-08
    return pd.concat([out, out.iloc[[5]]])  # an exact duplicate row, as at month edges


@pytest.fixture
def hot_root(tmp_path: Path) -> Path:
    d = tmp_path / HOT_DIR
    d.mkdir()
    _scada().to_csv(d / "scada_2023.csv.gz", index=False)
    pd.DataFrame(
        {
            "Turbine": ["T01", "T02", "T03", "T04"],
            "First date of AeroUp works": ["2023-01-05", "2023-01-02", "2022-05-01", "2023-01-04"],
            "Last date of AeroUp works": ["2023-01-09", "2023-01-02", "2022-05-03", "2023-01-04"],
        }
    ).to_csv(d / "Hill_of_Towie_AeroUp_install_dates.csv", index=False)
    pd.DataFrame(
        {
            "TimeOn": ["2023-01-02 00:00:05", "2023-01-01 03:00:00", "2023-01-01"],
            "TimeOff": ["2023-01-03 06:00:00", "", ""],
            "StationNr": [2304510, 2304512, 91],
            "Alarmcode": [3130, 999, 20],
        }
    ).to_csv(d / "alarms_2023.csv.gz", index=False)
    (d / "Hill_of_Towie_alarms_description.csv").write_text(
        "Alarm Code,Description,Stopping\n20,Large generator Cut-in,0\n3130,Pitch lubrication :,1\n"
    )
    return tmp_path


def test_load_hill_of_towie_layout(hot_root: Path) -> None:
    x, events = load_hill_of_towie(root=hot_root)

    assert x.index.tolist() == [DAY1, DAY2, DAY3]  # the 2022-12-31 23:50 period is trimmed
    assert x.columns.get_level_values(0).unique().tolist() == ["Values", "Energy", "Coverage", "WindSpeed"]
    assert x.columns.get_level_values(1).unique().tolist() == ["hot.T01", "hot.T02", "hot.T03", "hot.T04"]
    assert events.columns.tolist() == EPISODE_COLUMNS
    assert x[("Energy", "hot.T03")].tolist() == [1200 * 144 / 6] * 3
    assert x[("WindSpeed", "hot.T01")].tolist() == [8.0] * 3


def test_load_hill_of_towie_values_are_matched_peer_ratios(hot_root: Path) -> None:
    x, _ = load_hill_of_towie([2023], root=hot_root)
    v, cov = x["Values"], x["Coverage"]

    # day 1: all valid except T02's 2 h stop; the fleet median is 1100 kW with or without T02
    assert v.loc[DAY1].tolist() == pytest.approx([1000 / 1100, 1, 1200 / 1100, 1])
    assert cov.loc[DAY1, "hot.T02"] == pytest.approx(132 / 144)
    # day 2: T01 down; T03's non-binding 1500 kW limit keeps it valid, median of T02-T04 = 1100
    assert np.isnan(v.loc[DAY2, "hot.T01"]) and cov.loc[DAY2, "hot.T01"] == 0
    assert v.loc[DAY2, ["hot.T02", "hot.T03", "hot.T04"]].tolist() == pytest.approx([1, 1200 / 1100, 1])
    # day 3: T02 at its binding 1100 kW limit is excluded; T01 is back after 06:00 (108 of 144 periods),
    # before that the median is over T03 and T04 only (1150); T03's first period still starts at its day-2 limit
    # with only T04 unlimited (no quorum for the slack check), so T03 counts 143 periods
    assert np.isnan(v.loc[DAY3, "hot.T02"]) and cov.loc[DAY3, "hot.T02"] == 0
    assert v.loc[DAY3, "hot.T01"] == pytest.approx(1000 / 1100) and cov.loc[DAY3, "hot.T01"] == pytest.approx(0.75)
    assert v.loc[DAY3, "hot.T03"] == pytest.approx(1200 * 143 / (1150 * 35 + 1100 * 108))
    assert cov.loc[DAY3, "hot.T03"] == pytest.approx(143 / 144)


def test_load_hill_of_towie_events(hot_root: Path) -> None:
    _, events = load_hill_of_towie(root=hot_root)

    # T01's 30 h turbine error is a "fault" episode; T02's 2 h stop is too short; T01's AeroUp (after the
    # data), T03's (before it), T04's (on 2023-01-04, the last period's *end*) and all TuneUp rows (2024)
    # fall outside the loaded days
    assert events.to_dict("records") == [
        {"unit": "hot.T01", "cls": "fault", "depth": 1.0, "onset": DAY2, "end": DAY3},
        {"unit": "hot.T02", "cls": "upgrade", "depth": pytest.approx(np.nan, nan_ok=True), "onset": DAY2, "end": DAY3},
    ]


def test_load_hill_of_towie_alarms(hot_root: Path) -> None:
    alarms = load_hill_of_towie_alarms(root=hot_root)

    assert alarms["unit"].tolist() == ["hot.T03", "hot.T01"]  # station 91 (not a turbine) is dropped
    assert alarms["description"].fillna("").tolist() == ["", "Pitch lubrication"]
    assert alarms["stopping"].fillna(False).tolist() == [False, True]
    assert alarms["off"].isna().tolist() == [True, False]


def test_load_hill_of_towie_missing_year(hot_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_hill_of_towie([2022], root=hot_root)


def test_load_hill_of_towie_rejects_years_outside_the_record(hot_root: Path) -> None:
    with pytest.raises(ValidationError):
        load_hill_of_towie([2030], root=hot_root)


@pytest.mark.skipif(
    not (EXTERNAL_DIR / HOT_DIR / "SOURCE.json").is_file(),
    reason="Hill of Towie not downloaded (fetch_hill_of_towie.py)",
)
def test_load_hill_of_towie_real_2022() -> None:
    x, events = load_hill_of_towie([2022])

    assert x.shape == (365, 4 * 21)
    assert 0.5 < x["Values"].median().median() < 1.5
    upgrades = events[events["cls"] == "upgrade"]
    assert len(upgrades) == 20  # all but T13 (2021) start their AeroUp works in 2022
    assert upgrades["onset"].min() == pd.Timestamp("2022-07-14")  # T15
