"""CARE native protocol: score port against the package's outputs, event windows, per-event fleet, 10-min statistic."""

import json
import zipfile
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from anomalydetection.care import (
    CareEvent,
    broadcast_daily,
    care_evaluate_event,
    care_event_fleet,
    care_fleet_frames,
    care_pack_eval,
    care_score,
    care_unpack_eval,
    care_windows,
    peer_stat_10min,
)
from anomalydetection.datasets import CARE_PEER_SENSORS, CARE_ZIP, care_peer_fleet


def _ts(value: str) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(value))


FIXTURE = Path(__file__).parent / "fixtures" / "care_score_fixture.json"
POWER, SPEED = CARE_PEER_SENSORS["B"]


def _cases() -> list[tuple[str, int]]:
    data = json.loads(FIXTURE.read_text())
    return [(g, i) for g, v in data["groups"].items() for i in range(len(v["cases"]))]


@pytest.mark.parametrize(("group", "index"), _cases())
def test_care_evaluate_event_matches_package(group: str, index: int) -> None:
    data = json.loads(FIXTURE.read_text())["groups"][group]["cases"][index]
    exp = data["expected"]

    got = care_evaluate_event(
        pd.DatetimeIndex(pd.to_datetime(data["time"])),
        np.array(data["pred"]),
        np.array(data["normal"]),
        _ts(data["event_start"]),
        _ts(data["event_end"]),
        data["label"],
        data["event_id"],
        data["ignore_normal_index"],
    )

    for key in ("tp", "fp", "tn", "fn", "max_criticality"):
        assert getattr(got, key) == exp[key]
    for key in ("weighted_score", "f_beta_score", "accuracy"):
        want = exp[key]
        assert np.isnan(getattr(got, key)) if want is None else getattr(got, key) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("group", ["main", "no_detection", "accuracy_below_half"])
def test_care_score_matches_package(group: str) -> None:
    data = json.loads(FIXTURE.read_text())["groups"][group]
    evals = [
        care_evaluate_event(
            pd.DatetimeIndex(pd.to_datetime(c["time"])), np.array(c["pred"]), np.array(c["normal"]),
            _ts(c["event_start"]), _ts(c["event_end"]), c["label"], c["event_id"],
            c["ignore_normal_index"],
        )
        for c in data["cases"]
    ]  # fmt: skip
    final = data["final"]

    got = care_score(evals)

    assert got.score == pytest.approx(final["score"], abs=1e-12)
    assert got.coverage == pytest.approx(final["coverage"], abs=1e-12)
    assert got.earliness == pytest.approx(final["earliness"], abs=1e-12)
    assert got.reliability == pytest.approx(final["reliability"], abs=1e-12)
    assert got.accuracy == pytest.approx(final["accuracy"], abs=1e-12)
    assert (
        got.special_case
        == {"main": "", "no_detection": "no_detection", "accuracy_below_half": "accuracy_below_half"}[group]
    )


def test_care_score_needs_both_classes() -> None:
    t = pd.date_range("2022-01-01", periods=10, freq="10min")
    ev = care_evaluate_event(t, np.zeros(10, bool), np.ones(10, bool), _ts(str(t[0])), _ts(str(t[-1])), "anomaly")
    with pytest.raises(ValueError, match="at least 1 normal event"):
        care_score([ev])


def test_trivial_strategies_score_as_published() -> None:
    """All-normal and all-anomaly score 0; a coin flip scores about 0.5 (CARE paper, Fig. 3)."""
    rng = np.random.default_rng(0)
    n = 1500
    t = pd.date_range("2022-01-01", periods=n, freq="10min")
    start, end = t[300], t[1100]

    def run(kind: str) -> float:
        evals = []
        for k in range(40):
            label = "anomaly" if k % 2 == 0 else "normal"
            pred = {"none": np.zeros(n, bool), "all": np.ones(n, bool), "coin": rng.random(n) < 0.5}[kind]
            evals.append(care_evaluate_event(t, pred, np.ones(n, bool), start, end, label, k))  # type: ignore[arg-type]
        return care_score(evals).score

    assert run("none") == 0.0
    assert run("all") == 0.0  # normal accuracy 0 <= 0.5: the score is that accuracy
    assert run("coin") == pytest.approx(0.5, abs=0.08)


# ─── Event windows and the per-event fleet on a tiny farm B ────────────────────

EVENTS = """asset_id;event_id;event_label;event_start;event_start_id;event_end;event_end_id;event_description
0;1;anomaly;2023-01-05 00:00:00;0;2023-01-06 12:00:00;0;Rotor bearing
1;2;normal;2023-01-05 00:00:00;0;2023-01-06 12:00:00;0;
2;3;normal;2023-01-05 00:00:00;0;2023-01-06 12:00:00;0;
3;4;normal;2023-01-05 00:00:00;0;2023-01-06 12:00:00;0;
"""
DAYS = pd.date_range("2023-01-01", "2023-01-06 23:50", freq="10min")  # 6 days; days 1-4 train, 5-6 prediction


def _csv(asset: int) -> str:
    rows = []
    for i, ts in enumerate(DAYS):
        part = "train" if ts < pd.Timestamp("2023-01-05") else "prediction"
        status = 4 if (asset == 1 and part == "prediction" and ts.hour < 3) else 0
        wind = 8.0 + (i % 5) * 0.1
        power = 0.5 if asset != 3 else 0.4
        rows.append(f"{ts};{asset};{i};{part};{status};{power};{wind}")
    head = f"time_stamp;asset_id;id;train_test;status_type_id;{POWER};{SPEED}"
    return "\n".join([head, *rows]) + "\n"


@pytest.fixture
def care_root(tmp_path: Path) -> Path:
    prefix = "CARE_To_Compare/Wind Farm B/"
    (tmp_path / CARE_ZIP).parent.mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / CARE_ZIP, "w") as archive:
        archive.writestr(prefix + "event_info.csv", EVENTS)
        for event_id, asset in ((1, 0), (2, 1), (3, 2), (4, 3)):
            archive.writestr(f"{prefix}datasets/{event_id}.csv", _csv(asset))
    return tmp_path


def test_care_windows_reads_prediction_part_and_status(care_root: Path) -> None:
    events = care_windows("B", root=care_root)

    assert [e.event_id for e in events] == [1, 2, 3, 4]
    first, second = events[0], events[1]
    assert first.label == "anomaly" and second.label == "normal"
    assert len(first.time) == 2 * 144 and first.time[0] == pd.Timestamp("2023-01-05")
    assert first.train_start == pd.Timestamp("2023-01-01") and first.n_train == 4 * 144
    assert first.normal.all()
    assert not second.normal[:18].any() and second.normal[18:144].all() and not second.normal[144:162].any()
    assert first.on_clock and first.shift == pd.Timedelta(0)


def test_care_event_fleet_restricts_target_to_its_window_and_matches_peer_fleet(care_root: Path) -> None:
    power, wind = care_fleet_frames("B", root=care_root)
    event = care_windows("B", root=care_root)[0]

    x, hist_end, last_day = care_event_fleet(power, wind, event)
    reference, _ = care_peer_fleet("B", root=care_root)

    assert hist_end == pd.Timestamp("2023-01-05") and last_day == pd.Timestamp("2023-01-06")
    assert x.columns.tolist() == [("Values", f"careB.T{a}") for a in range(4)]
    assert x.index.equals(reference.index)
    pd.testing.assert_frame_equal(x, reference, check_freq=False)


def test_care_event_fleet_masks_target_outside_its_dataset(care_root: Path) -> None:
    power, wind = care_fleet_frames("B", root=care_root)
    event = care_windows("B", root=care_root)[0]
    # the target turbine has an extra, earlier window of the same asset in the linked series (before train_start)
    extra = pd.date_range("2022-12-20", periods=144, freq="10min")
    power = pd.concat([power, pd.DataFrame(np.nan, index=extra, columns=power.columns)]).sort_index()
    wind = pd.concat([wind, pd.DataFrame(np.nan, index=extra, columns=wind.columns)]).sort_index()
    power.loc[extra, "careB.T0"] = 0.9
    wind.loc[extra, :] = 8.0

    x, _, _ = care_event_fleet(power, wind, event)

    assert pd.isna(x.loc["2022-12-20", ("Values", "careB.T0")])  # outside the target's own dataset
    assert x.loc["2023-01-02", ("Values", "careB.T0")] == pytest.approx(0.5)


def test_care_event_fleet_drops_rows_after_last_prediction_step(care_root: Path) -> None:
    power, wind = care_fleet_frames("B", root=care_root)
    event = care_windows("B", root=care_root)[1].model_copy(
        update={"time": pd.date_range("2023-01-05", periods=144, freq="10min")}
    )

    x, _, last_day = care_event_fleet(power, wind, event)

    assert last_day == pd.Timestamp("2023-01-05") and x.index[-1] == pd.Timestamp("2023-01-05")


def test_care_event_fleet_masks_days_with_fewer_than_three_peers(care_root: Path) -> None:
    power, wind = care_fleet_frames("B", root=care_root)
    power = power.copy()
    power.loc["2023-01-02", ["careB.T1", "careB.T2"]] = np.nan  # only two turbines report that day
    event = care_windows("B", root=care_root)[0]

    x, _, _ = care_event_fleet(power, wind, event)

    assert x.loc["2023-01-02"].isna().all()
    assert x.loc["2023-01-03"].notna().all()


def test_care_event_is_a_frozen_model(care_root: Path) -> None:
    event = care_windows("B", root=care_root)[0]
    assert isinstance(event, CareEvent)
    assert CareEvent.model_config["frozen"] is True and CareEvent.model_config["extra"] == "forbid"


# ─── 10-min statistic and the broadcast ────────────────────────────────────────


def test_peer_stat_10min_flags_the_underperformer_and_only_it() -> None:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-01", periods=20 * 144, freq="10min")
    wind = pd.DataFrame(8.0 + rng.normal(0, 0.3, (len(idx), 1)) @ np.ones((1, 5)), index=idx, columns=list("abcde"))
    power = pd.DataFrame(0.5 + rng.normal(0, 0.01, (len(idx), 5)), index=idx, columns=wind.columns)
    power.loc[idx >= "2023-01-15", "e"] *= 0.6  # deficit in the monitored part

    z = peer_stat_10min(power, wind, _ts("2023-01-10"))

    late = z.loc["2023-01-17":]
    assert late["e"].mean() < -3
    assert late[list("abcd")].abs().mean().max() < 2
    assert z.loc[:"2023-01-01 10:00"].isna().all().all()  # the trailing window needs data first


def test_peer_stat_10min_is_causal() -> None:
    rng = np.random.default_rng(2)
    idx = pd.date_range("2023-01-01", periods=8 * 144, freq="10min")
    wind = pd.DataFrame(8.0, index=idx, columns=list("abcd"))
    power = pd.DataFrame(0.5 + rng.normal(0, 0.02, (len(idx), 4)), index=idx, columns=wind.columns)
    cut = pd.Timestamp("2023-01-06")
    full = peer_stat_10min(power, wind, _ts("2023-01-04"))
    changed = power.copy()
    changed.loc[changed.index > cut, "a"] = 0.0

    other = peer_stat_10min(changed, wind, _ts("2023-01-04"))

    pd.testing.assert_frame_equal(full.loc[:cut], other.loc[:cut])


def test_broadcast_daily_lags_one_day() -> None:
    days = pd.date_range("2023-01-03", periods=3, freq="D")
    alarm = pd.Series([False, True, True], index=days)
    steps = pd.date_range("2023-01-03 12:00", "2023-01-06 06:00", freq="6h")

    causal = broadcast_daily(alarm, steps)
    same_day = broadcast_daily(alarm, steps, lag_days=0)

    assert causal.tolist() == [False] * 6 + [True] * 6  # a step of day d takes the state of day d - 1
    assert same_day.tolist() == [False] * 2 + [True] * 8 + [False] * 2  # 6 Jan is not in the series


@pytest.mark.parametrize(("group", "index"), _cases())
def test_care_pack_unpack_round_trips_the_score_fields(group: str, index: int) -> None:
    data = json.loads(FIXTURE.read_text())["groups"][group]["cases"][index]
    ev = care_evaluate_event(
        pd.DatetimeIndex(pd.to_datetime(data["time"])), np.array(data["pred"]), np.array(data["normal"]),
        _ts(data["event_start"]), _ts(data["event_end"]), data["label"], data["event_id"], data["ignore_normal_index"],
    )  # fmt: skip

    back = care_unpack_eval(care_pack_eval(ev), ev.event_id, ev.label)

    assert (back.tp, back.fp, back.tn, back.fn, back.max_criticality) == (
        ev.tp,
        ev.fp,
        ev.tn,
        ev.fn,
        ev.max_criticality,
    )
    assert back.accuracy == ev.accuracy
    assert (np.isnan(back.f_beta_score) and np.isnan(ev.f_beta_score)) or back.f_beta_score == ev.f_beta_score
    assert (np.isnan(back.weighted_score) and np.isnan(ev.weighted_score)) or back.weighted_score == ev.weighted_score
