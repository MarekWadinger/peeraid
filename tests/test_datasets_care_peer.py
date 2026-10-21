"""CARE peer-residual fleet adapter: daily proxy and episodes on a tiny fixture farm; real-data check skips."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalydetection.datasets import CARE_PEER_SENSORS, CARE_ZIP, EXTERNAL_DIR, care_peer_fleet
from anomalydetection.episodes import EPISODE_COLUMNS
from anomalydetection.peer import peer_residuals

POWER, SPEED = CARE_PEER_SENSORS["B"]
DAYS = ["2023-01-01", "2023-01-02", "2023-01-04"]  # 2023-01-03 has no data at all

# event 2: turbine 1 underperforms on 2 Jan; event 1: turbine 0 on 4 Jan, a calm day (no proxy -> depth NaN)
EVENTS = """asset_id;event_id;event_label;event_start;event_start_id;event_end;event_end_id;event_description
0;1;anomaly;2023-01-04 01:00:00;0;2023-01-04 05:00:00;0;Rotor bearing
1;2;anomaly;2023-01-02 06:00:00;0;2023-01-02 18:00:00;0; high temperature in transformer cell
2;3;normal;2023-01-01 00:00:00;0;2023-01-01 10:00:00;0;
3;4;normal;2023-01-01 00:00:00;0;2023-01-01 05:00:00;0;
"""


def _window(asset: int, steps: int = 144) -> str:
    rows = []
    for day in DAYS:
        for i, ts in enumerate(pd.date_range(day, periods=steps, freq="10min")):
            wind = 2.0 if day == DAYS[2] else 15.0 if (day == DAYS[0] and i < 72) else 8.0  # calm 4 Jan
            power = 1.0 if wind > 12 else 0.25 if (asset == 1 and day == DAYS[1]) else 0.5
            rows.append(f"{ts};{asset};{i};train;0;{power};{wind}")
    return "\n".join([f"time_stamp;asset_id;id;train_test;status_type_id;{POWER};{SPEED}", *rows]) + "\n"


@pytest.fixture
def care_root(tmp_path: Path) -> Path:
    # four turbines, three days with data; turbine 3 has only 60 of 144 steps a day (< 50 % valid)
    prefix = "CARE_To_Compare/Wind Farm B/"
    (tmp_path / CARE_ZIP).parent.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / CARE_ZIP, "w") as archive:
        archive.writestr(prefix + "event_info.csv", EVENTS)
        for event_id, asset in ((1, 0), (2, 1), (3, 2)):
            archive.writestr(f"{prefix}datasets/{event_id}.csv", _window(asset))
        archive.writestr(prefix + "datasets/4.csv", _window(3, steps=60))
    return tmp_path


def test_care_peer_fleet_daily_proxy(care_root: Path) -> None:
    x, _ = care_peer_fleet("B", root=care_root)

    assert x.columns.tolist() == [("Values", f"careB.T{a}") for a in range(4)]
    assert x.index.equals(pd.date_range("2023-01-01", "2023-01-04", freq="D"))  # gap day kept as a NaN row
    # 1 Jan: the 72 steps above 12 m/s (power 1.0) are gated out, so the mean is over the 8 m/s steps only
    assert x.loc["2023-01-01", ("Values", "careB.T0")] == pytest.approx(0.5)
    assert x.loc["2023-01-02", ("Values", "careB.T1")] == pytest.approx(0.25)
    assert x[("Values", "careB.T3")].isna().all()  # 60 / 144 steps < min_valid
    assert x.loc[["2023-01-03", "2023-01-04"]].isna().all().all()  # no data; calm day (no gated step)


def test_care_peer_fleet_min_steps(care_root: Path) -> None:
    x, _ = care_peer_fleet("B", min_steps=100, root=care_root)
    assert x.loc["2023-01-01"].isna().all()  # 72 gated steps < 100
    assert x.loc["2023-01-02"].notna().sum() == 3


def test_care_peer_fleet_episodes(care_root: Path) -> None:
    x, episodes = care_peer_fleet("B", root=care_root)

    assert episodes.columns.tolist() == EPISODE_COLUMNS
    assert episodes["unit"].tolist() == ["careB.T1", "careB.T0"]  # anomaly events only, sorted by onset
    assert episodes["cls"].tolist() == ["high temperature in transformer cell", "Rotor bearing"]
    assert episodes["onset"].tolist() == [pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-04")]
    assert episodes["end"].equals(episodes["onset"])
    # depth = -peer residual: 0.25 / median(0.5, 0.25, 0.5) - 1 = -0.5; the calm-day event has no residual
    residual = peer_residuals(x, groups="string").loc["2023-01-02", "careB.T1"]
    assert episodes["depth"].iloc[0] == pytest.approx(-residual) == pytest.approx(0.5)
    assert np.isnan(episodes["depth"].iloc[1])


@pytest.mark.skipif(
    not (EXTERNAL_DIR / "care" / "SOURCE.json").is_file(), reason="CARE not downloaded (scripts/fetch_care.py)"
)
def test_care_peer_fleet_real_farm_b() -> None:
    x, episodes = care_peer_fleet("B")
    assert x.shape[1] == 9 and x.columns.get_level_values(1).str.startswith("careB.T").all()
    assert len(episodes) == 6 and episodes["unit"].isin(x.columns.get_level_values(1)).all()
    assert 0 < x.notna().to_numpy().mean() < 1
