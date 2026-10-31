"""Real-label benchmark loaders: label rules on tiny fixtures; real-data checks skip when not downloaded."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalydetection.datasets import (
    CARE_PEER_SENSORS,
    CARE_ZIP,
    EXTERNAL_DIR,
    HOT_DIR,
    HOT_HELDOUT,
    LEAD_DIR,
    LEAD_METADATA,
    LEAD_ZIP,
    PVDAQ_DAILY,
    PVDAQ_DIR,
    _hot_downtime,
    _hot_scada_roots,
    care_status_labels,
    hill_of_towie_fault_labels,
    load_lead,
    pvdaq_2107_labels,
)
from anomalydetection.episodes import EPISODE_COLUMNS
from anomalydetection.peer import peer_residuals


def _assert_contract(r) -> None:
    units = r.X["Values"].columns
    assert r.episodes.columns.tolist() == EPISODE_COLUMNS
    assert r.episodes["unit"].isin(units).all()
    assert r.lost_energy.columns.equals(units) and r.lost_energy.index.equals(r.X.index)
    assert r.lost_energy.notna().all().all() and (r.lost_energy.to_numpy() >= 0).all()
    for _, group in r.episodes.groupby("unit"):  # disjoint per unit (ticket_metrics assumes it)
        g = group.sort_values("onset")
        assert (g["onset"].iloc[1:].to_numpy() > g["end"].iloc[:-1].to_numpy()).all()


# ─── PVDAQ 2107 ────────────────────────────────────────────────────────────────


@pytest.fixture
def pvdaq_root(tmp_path: Path) -> Path:
    days = pd.date_range("2020-01-01", periods=40, freq="D", name="date")
    v = pd.DataFrame(100.0, index=days, columns=[f"2107.inv{i:02d}" for i in range(1, 8)])  # 6, 7 healthy
    v.iloc[3:5, 0], v.iloc[5, 0], v.iloc[6, 0] = 0.0, np.nan, 0.5  # outage 3..6 across a NaN day
    v.iloc[10] = 5.0  # fleet-dark day (median 5 < 10 % of the rolling max 100) ...
    v.iloc[10, 1] = 0.0  # ... so this zero is not an outage
    v.iloc[20:36, 2] = 50.0  # 16 days at half output: silver partial
    v.iloc[20:31, 3] = 50.0  # 11 days: too short
    v.iloc[20:36, 4] = 50.0
    v.iloc[27, 4] = 0.0  # a zero-output day splits it into 7 + 8 days (both too short) and an outage
    d = tmp_path / PVDAQ_DIR / "2107"
    d.mkdir(parents=True)
    v.to_csv(d / PVDAQ_DAILY)
    return tmp_path


def test_pvdaq_2107_labels_outage_and_silver(pvdaq_root: Path) -> None:
    r = pvdaq_2107_labels(root=pvdaq_root)

    _assert_contract(r)
    ep = r.episodes.set_index(["unit", "cls"])
    assert ep.index.tolist() == [("2107.inv01", "outage"), ("2107.inv03", "silver_partial"), ("2107.inv05", "outage")]
    day = r.X.index
    assert ep.loc[("2107.inv01", "outage"), ["onset", "end"]].tolist() == [day[3], day[6]]
    assert ep.loc[("2107.inv01", "outage"), "depth"] == pytest.approx(1 - 0.5 / 100 / 3)
    assert ep.loc[("2107.inv03", "silver_partial"), ["onset", "end"]].tolist() == [day[20], day[35]]
    assert ep.loc[("2107.inv03", "silver_partial"), "depth"] == pytest.approx(0.5)
    assert ep.loc[("2107.inv05", "outage"), ["onset", "end"]].tolist() == [day[27], day[27]]
    lost = r.lost_energy
    assert lost["2107.inv01"].iloc[3:7].tolist() == [100.0, 100.0, 0.0, 99.5]  # NaN day adds 0
    assert lost["2107.inv03"].sum() == pytest.approx(16 * 50.0)
    assert lost["2107.inv02"].sum() == 0.0 and lost["2107.inv04"].sum() == 0.0


def test_pvdaq_2107_labels_thresholds(pvdaq_root: Path) -> None:
    r = pvdaq_2107_labels(partial_days=10, zero_share=0.001, root=pvdaq_root)
    ep = r.episodes
    assert ("2107.inv04", "silver_partial") in set(zip(ep["unit"], ep["cls"], strict=True))
    outage = ep[(ep["unit"] == "2107.inv01") & (ep["cls"] == "outage")]
    assert outage["end"].item() == r.X.index[4]  # 0.5 kWh is no longer < 0.1 % of 100


@pytest.mark.skipif(not (EXTERNAL_DIR / PVDAQ_DIR / "2107" / PVDAQ_DAILY).is_file(), reason="PVDAQ not fetched")
def test_pvdaq_2107_labels_real() -> None:
    r = pvdaq_2107_labels()
    _assert_contract(r)
    counts = r.episodes["cls"].value_counts()
    assert counts["outage"] > 100 and 0 < counts["silver_partial"] < 50
    inv14 = r.episodes[(r.episodes["unit"] == "2107.inv14") & (r.episodes["onset"] == "2024-06-08")]
    assert inv14["cls"].tolist() == ["outage"]


# ─── Hill of Towie ─────────────────────────────────────────────────────────────

T1, T2 = pd.Timestamp("2022-12-30"), pd.Timestamp("2023-01-04")


def _hot_scada(down: dict[int, list[tuple[str, str, str]]]) -> pd.DataFrame:
    """3 turbines, period starts T1..T2 (stamped at the period end); down = {turbine: [(start, stop, timer)]}."""
    starts = pd.date_range(T1, T2, freq="10min", inclusive="left")
    rows = []
    for t in (1, 2, 3):
        f = pd.DataFrame({"TimeStamp": starts + pd.Timedelta("10min"), "StationId": 2304509 + t})
        f["wtc_ActPower_mean"], f["wtc_PowerRef_endvalue"], f["wtc_AcWindSp_mean"] = 600.0, 2300.0, 8.0
        f["wtc_ScReToOp_timeon"] = 600.0
        for cause in ("Tur", "Grd", "Env", "Com"):
            f[f"wtc_Sc{cause}Sto_timeon"] = 0.0
        for a, b, timer in down.get(t, []):
            hit = (starts >= pd.Timestamp(a)) & (starts < pd.Timestamp(b))
            f.loc[hit, ["wtc_ActPower_mean", "wtc_ScReToOp_timeon", timer]] = [0.0, 0.0, 600.0]
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def hot_roots(tmp_path: Path) -> list[Path]:
    scada = _hot_scada(
        {
            1: [("2022-12-31 12:00", "2023-01-01 18:00", "wtc_ScTurSto_timeon")],  # fault across the year/root edge
            2: [("2023-01-01 00:00", "2023-01-03 00:00", "wtc_ScComSto_timeon")],  # commanded: dropped
            3: [  # two fault runs > 1 day, 2 h of readiness between them on 2 Jan: one episode
                ("2023-01-01 00:00", "2023-01-02 06:00", "wtc_ScTurSto_timeon"),
                ("2023-01-02 08:00", "2023-01-03 12:00", "wtc_ScTurSto_timeon"),
            ],
        }
    )
    roots = []
    for name, year in (("old", 2022), ("new", 2023)):
        d = tmp_path / name / HOT_DIR
        d.mkdir(parents=True)
        # a year file holds the periods *stamped* in that year, like the real files
        scada[scada["TimeStamp"].dt.year == year].to_csv(d / f"scada_{year}.csv.gz", index=False)
        roots.append(d.parent)
    return roots


def test_hill_of_towie_fault_labels(hot_roots: list[Path]) -> None:
    r = hill_of_towie_fault_labels(roots=hot_roots)

    _assert_contract(r)
    v = r.X["Values"]
    assert r.X.columns.get_level_values(0).unique().tolist() == ["Values"]
    assert v.columns.tolist() == ["hot.T01", "hot.T02", "hot.T03"]
    assert v.index[0] == pd.Timestamp("2022-12-30") and v.index[-1] == pd.Timestamp("2023-01-03")
    assert v.loc["2022-12-30", "hot.T01"] == pytest.approx(600 * 144 / 6)
    ep = r.episodes
    assert ep[["unit", "cls"]].to_numpy().tolist() == [["hot.T01", "fault"], ["hot.T03", "fault"]]
    assert ep["onset"].tolist() == [pd.Timestamp("2022-12-31"), pd.Timestamp("2023-01-01")]
    assert ep["end"].tolist() == [pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-03")]
    assert (ep["depth"] > 0.9).all()
    # lost = fleet median - own on episode days; on 1 Jan all three are down, so the median is 0
    assert r.lost_energy.loc["2022-12-31", "hot.T01"] == pytest.approx(14400 - 7200)
    assert r.lost_energy.loc["2023-01-01"].sum() == 0.0
    assert r.lost_energy["hot.T02"].sum() == 0.0


def test_hill_of_towie_fault_labels_years_and_coverage(hot_roots: list[Path]) -> None:
    r = hill_of_towie_fault_labels(years=[2023], roots=hot_roots)
    assert r.X.index[0] == pd.Timestamp("2023-01-01")  # the 2022-12-31 23:50 edge period is trimmed
    assert r.episodes["unit"].tolist() == ["hot.T03"]  # T01's run starts in 2022, not loaded
    with pytest.raises(FileNotFoundError):
        hill_of_towie_fault_labels(years=[2021], roots=hot_roots)


def test_hill_of_towie_fault_labels_masks_sparse_days(tmp_path: Path) -> None:
    scada = _hot_scada({})
    scada = scada[
        ~((scada["StationId"] == 2304511) & (scada["TimeStamp"].dt.date == pd.Timestamp("2023-01-02").date()))
    ]
    d = tmp_path / HOT_DIR
    d.mkdir()
    scada[scada["TimeStamp"].dt.year == 2023].to_csv(d / "scada_2023.csv.gz", index=False)
    r = hill_of_towie_fault_labels(roots=[tmp_path])
    v = r.X["Values"]
    assert np.isnan(v.loc["2023-01-02", "hot.T02"]) and v.loc["2023-01-02", "hot.T01"] > 0
    assert r.episodes.empty


@pytest.mark.skipif(
    not (EXTERNAL_DIR / HOT_HELDOUT / HOT_DIR / "scada_2016.csv.gz").is_file()
    or not (EXTERNAL_DIR / HOT_DIR / "scada_2020.csv.gz").is_file(),
    reason="Hill of Towie (2016-2019 and 2020-2024) not fetched",
)
def test_hill_of_towie_fault_labels_real() -> None:
    r = hill_of_towie_fault_labels()
    _assert_contract(r)
    assert r.X.shape[1] == 21 and r.X.index[0] == pd.Timestamp("2016-01-01")
    assert set(r.episodes["cls"]) == {"fault"} and len(r.episodes) > 150
    assert r.episodes["onset"].dt.year.min() == 2016


@pytest.mark.skipif(
    not (EXTERNAL_DIR / HOT_HELDOUT / HOT_DIR / "scada_2016.csv.gz").is_file()
    or not (EXTERNAL_DIR / HOT_DIR / "scada_2020.csv.gz").is_file(),
    reason="Hill of Towie (2016-2019 and 2020-2024) not fetched",
)
def test_hill_of_towie_label_rule_defaults_and_merge_gap_monotone() -> None:
    ref = hill_of_towie_fault_labels().episodes
    explicit = hill_of_towie_fault_labels(merge_hours=1.0, dominance="plurality").episodes
    assert ref.equals(explicit) and len(ref) == 206  # 184 of them start after the history year of the benchmark fold
    assert (ref["onset"] >= pd.Timestamp("2017-01-01")).sum() == 184
    scada = _hot_scada_roots([EXTERNAL_DIR, EXTERNAL_DIR / HOT_HELDOUT], None)
    counts = [len(_hot_downtime(scada, 0.5, gap)) for gap in (1.0, 6.0, 24.0)]  # any length: merging only joins runs
    assert counts[0] >= counts[1] >= counts[2]
    majority = hill_of_towie_fault_labels(dominance="majority").episodes
    assert len(majority) <= len(ref)


# ─── CARE ──────────────────────────────────────────────────────────────────────

POWER, SPEED = CARE_PEER_SENSORS["B"]
CARE_DAYS = pd.date_range("2023-01-01", periods=4, freq="D")
CARE_EVENTS = """asset_id;event_id;event_label;event_start;event_start_id;event_end;event_end_id;event_description
0;1;anomaly;2023-01-02 01:00:00;0;2023-01-02 05:00:00;0;Gearbox
1;2;normal;2023-01-01 00:00:00;0;2023-01-01 10:00:00;0;
2;3;normal;2023-01-01 00:00:00;0;2023-01-01 05:00:00;0;
3;4;normal;2023-01-01 00:00:00;0;2023-01-01 05:00:00;0;
"""
# turbine -> {day index: (status code, abnormal steps)}
CARE_STATUS = {0: {1: (3, 100), 2: (3, 100)}, 1: {3: (1, 72)}, 2: {0: (5, 71)}, 3: {}}


def _care_window(asset: int) -> str:
    rows = []
    for d, day in enumerate(CARE_DAYS):
        code, n = CARE_STATUS[asset].get(d, (0, 0))
        for i, ts in enumerate(pd.date_range(day, periods=144, freq="10min")):
            status = code if i < n else 2 if i % 2 else 0  # idling counts as normal
            power = 0.1 if n >= 72 else 0.5
            rows.append(f"{ts};{asset};{i};train;{status};{power};8.0")
    return "\n".join([f"time_stamp;asset_id;id;train_test;status_type_id;{POWER};{SPEED}", *rows]) + "\n"


@pytest.fixture
def care_root(tmp_path: Path) -> Path:
    prefix = "CARE_To_Compare/Wind Farm B/"
    (tmp_path / CARE_ZIP).parent.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / CARE_ZIP, "w") as archive:
        archive.writestr(prefix + "event_info.csv", CARE_EVENTS)
        for event_id, asset in ((1, 0), (2, 1), (3, 2), (4, 3)):
            archive.writestr(f"{prefix}datasets/{event_id}.csv", _care_window(asset))
    return tmp_path


def test_care_status_labels(care_root: Path) -> None:
    r = care_status_labels("B", root=care_root)

    _assert_contract(r)
    assert r.X.columns.tolist() == [("Values", f"careB.T{a}") for a in range(4)]
    ep = r.episodes
    assert ep[["unit", "cls"]].to_numpy().tolist() == [["careB.T0", "status_service"], ["careB.T1", "status_derated"]]
    assert ep["onset"].tolist() == [CARE_DAYS[1], CARE_DAYS[3]]
    assert ep["end"].tolist() == [CARE_DAYS[2], CARE_DAYS[3]]
    # depth = -(0.1 / median(0.1, 0.5, 0.5, 0.5) - 1) = 0.8; lost = 0.5 - 0.1 per episode day
    assert ep["depth"].tolist() == pytest.approx([0.8, 0.8])
    assert r.lost_energy["careB.T0"].tolist() == pytest.approx([0, 0.4, 0.4, 0])
    assert r.lost_energy[["careB.T2", "careB.T3"]].sum().sum() == 0.0
    residual = peer_residuals(r.X, groups="string").loc[CARE_DAYS[1], "careB.T0"]
    assert residual == pytest.approx(-0.8)

    long = care_status_labels("B", min_days=2, root=care_root)
    assert long.episodes["unit"].tolist() == ["careB.T0"]
    assert care_status_labels("B", down_share=0.4, root=care_root).episodes["unit"].tolist() == [
        "careB.T2",
        "careB.T0",
        "careB.T1",
    ]


@pytest.mark.skipif(not (EXTERNAL_DIR / "care" / "SOURCE.json").is_file(), reason="CARE not downloaded")
def test_care_status_labels_real_farm_b() -> None:
    r = care_status_labels("B", min_days=2)
    _assert_contract(r)
    assert r.X.shape[1] == 9 and 20 < len(r.episodes) < 200
    assert r.episodes["cls"].str.startswith("status_").all()


# ─── LEAD1.0 ───────────────────────────────────────────────────────────────────


@pytest.fixture
def lead_root(tmp_path: Path) -> Path:
    hours = pd.date_range("2016-01-01", periods=72, freq="h")
    rows = []
    for b in (1, 2, 3):
        reading, anomaly = np.full(72, 1.0), np.zeros(72, dtype=int)
        if b == 1:
            reading[5:7], anomaly[5:7] = 0.1, 1  # a 2-hour dip on day 1
        if b == 2:
            reading[34], anomaly[34] = 5.0, 1  # a 1-hour spike on day 2
            reading[48:54] = np.nan  # 6 missing hours on day 3: 18 / 24 < 80 %
        rows.append(pd.DataFrame({"building_id": b, "timestamp": hours, "meter_reading": reading, "anomaly": anomaly}))
    d = tmp_path / LEAD_DIR
    d.mkdir()
    csv = pd.concat(rows).sort_values(["timestamp", "building_id"]).to_csv(index=False)
    with zipfile.ZipFile(d / LEAD_ZIP, "w") as archive:
        archive.writestr("lead1.0-small.csv", csv)
    pd.DataFrame(
        {
            "building_id": ["x", "a", "b", "c"],
            "building_id_kaggle": [np.nan, 1, 2, 3],
            "site_id_kaggle": [0, 0, 0, 1],
            "sqm": [9.0, 2.0, 4.0, 1.0],
        }
    ).to_csv(d / LEAD_METADATA, index=False)
    return tmp_path


def test_load_lead_hourly(lead_root: Path) -> None:
    r = load_lead(freq="h", scale="raw", root=lead_root)

    _assert_contract(r)
    v = r.X["Values"]
    assert v.columns.tolist() == ["lead00.b0001", "lead00.b0002", "lead01.b0003"]
    assert len(v) == 72 and v["lead00.b0002"].isna().sum() == 6
    ep = r.episodes
    assert ep["unit"].tolist() == ["lead00.b0001", "lead00.b0002"]
    assert ep["cls"].tolist() == ["dip", "spike"]
    assert ep["depth"].tolist() == pytest.approx([0.9, -4.0])
    assert ep["onset"].tolist() == [pd.Timestamp("2016-01-01 05:00"), pd.Timestamp("2016-01-02 10:00")]
    assert ep["end"].tolist() == [pd.Timestamp("2016-01-01 06:00"), pd.Timestamp("2016-01-02 10:00")]
    assert r.lost_energy.to_numpy().sum() == 0.0
    assert set(peer_residuals(r.X, groups="string").columns) == set(v.columns)


def test_load_lead_daily(lead_root: Path) -> None:
    r = load_lead(root=lead_root)

    v = r.X["Values"]
    assert v.index.tolist() == list(pd.date_range("2016-01-01", periods=3, freq="D"))
    assert v.loc["2016-01-01", "lead00.b0001"] == pytest.approx((22 + 0.2) / 2)  # kWh / m2
    assert v.loc["2016-01-02", "lead00.b0002"] == pytest.approx((23 + 5) / 4)
    assert np.isnan(v.loc["2016-01-03", "lead00.b0002"])
    assert r.episodes["onset"].tolist() == [pd.Timestamp("2016-01-01"), pd.Timestamp("2016-01-02")]
    assert r.episodes["end"].equals(r.episodes["onset"])
    assert load_lead(min_hours=2, root=lead_root).episodes["unit"].tolist() == ["lead00.b0001"]
    assert not np.isnan(load_lead(min_valid=0.7, root=lead_root).X.loc["2016-01-03", ("Values", "lead00.b0002")])


@pytest.mark.skipif(
    not (EXTERNAL_DIR / LEAD_DIR / LEAD_ZIP).is_file(), reason="LEAD not fetched (scripts/fetch_lead.py)"
)
def test_load_lead_real() -> None:
    r = load_lead(freq="h")
    _assert_contract(r)
    v = r.X["Values"]
    assert v.shape == (8784, 200) and v.isna().to_numpy().sum() > 100_000
    assert v.columns.str.split(".").str[0].nunique() == 14
    assert len(r.episodes) > 5000


def test_hill_of_towie_fault_labels_min_hours_floor(hot_roots: list[Path]) -> None:
    default = hill_of_towie_fault_labels(roots=hot_roots)
    assert default.episodes[["unit", "onset", "end"]].equals(
        hill_of_towie_fault_labels(roots=hot_roots, min_hours=24.0).episodes[["unit", "onset", "end"]]
    )
    r = hill_of_towie_fault_labels(
        roots=hot_roots, min_hours=29.0
    )  # T01 30 h kept; T03 runs of 30 h and 28 h: one kept
    assert r.episodes[["unit", "onset", "end"]].astype(str).to_numpy().tolist() == [
        ["hot.T01", "2022-12-31", "2023-01-01"],
        ["hot.T03", "2023-01-01", "2023-01-02"],
    ]
    assert hill_of_towie_fault_labels(roots=hot_roots, min_hours=48.0).episodes.empty
