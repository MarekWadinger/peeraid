import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.episodes import (
    EPISODE_COLUMNS,
    TICKET_COLUMNS,
    EpisodeFleet,
    PVEpisodeClass,
    inject_pv_episodes,
    make_synthetic_episodes,
    ticket_metrics,
    tickets_from_alarms,
)

DAYS = pd.date_range("2021-01-01", periods=30, freq="D", name="_time")


@pytest.fixture(scope="module")
def pv() -> pd.DataFrame:
    return json_to_df("data/se_daily.json")


def _episodes(*rows: tuple) -> pd.DataFrame:
    """Episodes (unit, cls, depth, onset day, end day) on ``DAYS``."""
    table = [{"unit": u, "cls": c, "depth": d, "onset": DAYS[o], "end": DAYS[e]} for u, c, d, o, e in rows]
    return pd.DataFrame(table, columns=EPISODE_COLUMNS)


def _rows(table: pd.DataFrame) -> list[SimpleNamespace]:
    return [SimpleNamespace(**row) for row in table.to_dict("records")]


def _tickets(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame([{"unit": u, "open": DAYS[o], "close": DAYS[c]} for u, o, c in rows], columns=TICKET_COLUMNS)


def _lost(units: tuple[str, ...] = ("a", "b"), **spans: tuple[int, int]) -> pd.DataFrame:
    """1 kWh lost per day on each unit's span (inclusive)."""
    lost = pd.DataFrame(0.0, index=DAYS, columns=pd.Index(units))
    for unit, (lo, hi) in spans.items():
        lost.iloc[lo : hi + 1, lost.columns.get_loc(unit)] = 1.0
    return lost


# ─── tickets_from_alarms ─────────────────────────────────


def test_tickets_are_runs_of_consecutive_alarms() -> None:
    alarms = pd.DataFrame(False, index=DAYS[:8], columns=pd.Index(["a", "b"]))
    alarms.iloc[[1, 2, 3, 6], 0] = True
    alarms.iloc[[0, 7], 1] = True
    tickets = tickets_from_alarms(alarms)
    expected = _tickets(("a", 1, 3), ("a", 6, 6), ("b", 0, 0), ("b", 7, 7))
    pd.testing.assert_frame_equal(tickets, expected)


def test_tickets_from_no_alarms_and_bad_input() -> None:
    alarms = pd.DataFrame(False, index=DAYS, columns=pd.Index(["a"]))
    tickets = tickets_from_alarms(alarms)
    assert list(tickets.columns) == TICKET_COLUMNS and tickets.empty
    with pytest.raises(ValueError, match="boolean"):
        tickets_from_alarms(alarms.astype(int))
    with pytest.raises(ValueError, match="DatetimeIndex"):
        tickets_from_alarms(alarms.iloc[::-1])


def test_ticket_length_cap_splits_long_runs() -> None:
    alarms = pd.DataFrame(False, index=DAYS[:10], columns=pd.Index(["a", "b"]))
    alarms.iloc[0:7, 0] = True
    alarms.iloc[8:10, 1] = True
    tickets = tickets_from_alarms(alarms, max_days=3)
    expected = _tickets(("a", 0, 2), ("a", 3, 5), ("a", 6, 6), ("b", 8, 9))
    pd.testing.assert_frame_equal(tickets, expected)


# ─── ticket_metrics ──────────────────────────────────────


def test_ewr_counts_energy_from_detection_plus_lag() -> None:
    episodes = _episodes(("a", "outage", 1.0, 10, 19))
    lost = _lost(a=(10, 19))
    # detected on day 12: energy from day 14 to 19 (6 of 10 kWh) is recovered
    m = ticket_metrics(_tickets(("a", 12, 25)), episodes, lost)
    assert m["ewr"] == pytest.approx(0.6)
    assert m["ttd_median"] == 2 and m["recall"] == 1
    assert ticket_metrics(_tickets(("a", 12, 25)), episodes, lost, lag=0)["ewr"] == pytest.approx(0.8)
    assert ticket_metrics(_tickets(), episodes, lost)["ewr"] == 0  # undetected adds nothing


def test_ewr_and_recall_by_depth_bin() -> None:
    episodes = _episodes(("a", "outage", 1.0, 0, 9), ("b", "partial", 0.1, 0, 9))
    lost = _lost(a=(0, 9), b=(0, 9))
    lost["b"] *= 3  # b loses 30 kWh, a 10 kWh
    m = ticket_metrics(_tickets(("b", 0, 9)), episodes, lost, lag=0)
    assert m["ewr"] == pytest.approx(0.75)
    assert m["recall"] == 0.5
    assert m["recall_depth_le10"] == 1 and m["recall_depth_ge33"] == 0
    assert m["ewr_depth_ge33"] == 0 and m["ewr_depth_le10"] == 1 and m["n_episodes_depth_ge33"] == 1
    assert not any("cls" in key for key in m)  # classes are pooled


def test_true_and_false_tickets_with_grace() -> None:
    episodes = _episodes(("a", "outage", 1.0, 10, 14))
    lost = _lost(a=(10, 14))
    tickets = _tickets(
        ("a", 2, 4),  # before the episode: false
        ("a", 16, 17),  # opens 2 days after the end: true with grace 2
        ("a", 20, 20),  # far after: false
        ("b", 11, 12),  # other unit: false
    )
    m = ticket_metrics(tickets, episodes, lost, n_unit_months=10.0, budget=15.0)
    assert m["n_tickets"] == 4 and m["n_false"] == 3
    assert m["precision"] == 0.25
    assert m["false_tickets_per_100_unit_months"] == pytest.approx(30)
    assert m["false_tickets_per_100_unit_months_lo"] == pytest.approx(6.1867, abs=1e-3)  # Garwood, 3 events
    assert m["false_tickets_per_100_unit_months_hi"] == pytest.approx(87.673, abs=1e-2)
    assert (m["adherence"], m["adherence_lo"]) == pytest.approx((2.0, 6.1867 / 15), abs=1e-4)
    # alarm days outside [onset - 2, end + 2] = days 8-16: a 2-4 (3), a 17 (1), a 20 (1), b 11-12 (2)
    assert m["false_ticket_days_per_100_unit_months"] == pytest.approx(70)
    assert m["recall"] == 1 and m["ttd_median"] == 6  # late ticket detects at day 16, nothing recovered
    assert m["ewr"] == 0
    strict = ticket_metrics(tickets, episodes, lost, n_unit_months=10.0, grace=1)
    assert strict["n_false"] == 4 and strict["recall"] == 0 and math.isnan(strict["ttd_median"])
    assert "adherence" not in strict


def test_covered_detection_counts_any_open_ticket() -> None:
    episodes = _episodes(("a", "outage", 1.0, 10, 19), ("b", "outage", 1.0, 10, 19), ("c", "outage", 1.0, 10, 19))
    lost = _lost(("a", "b", "c"), a=(10, 19), b=(10, 19), c=(10, 19))
    tickets = _tickets(
        ("a", 5, 29),  # latched before the onset: false, but the unit is covered from the onset
        ("b", 2, 8),  # closed before the onset: not covered
        ("c", 14, 16),  # opens inside: strict and covered agree
    )
    m = ticket_metrics(tickets, episodes, lost, lag=0)
    assert m["recall"] == pytest.approx(1 / 3) and m["ewr"] == pytest.approx(6 / 30)
    assert m["recall_covered"] == pytest.approx(2 / 3) and m["ewr_covered"] == pytest.approx(16 / 30)
    assert m["recall_covered_depth_ge33"] == m["recall_covered"]
    late = ticket_metrics(_tickets(("a", 21, 22)), episodes.iloc[:1], lost, lag=0)  # opens within the grace
    assert late["recall"] == late["recall_covered"] == 1 and late["ewr_covered"] == late["ewr"] == 0


def test_latched_ticket_is_false_and_charged_per_day() -> None:
    episodes = _episodes(("a", "outage", 1.0, 10, 14))
    lost = _lost(a=(10, 14))
    m = ticket_metrics(_tickets(("a", 8, 11)), episodes, lost, n_unit_months=100.0)
    assert m["n_false"] == 1 and m["recall"] == 0 and m["ewr"] == 0
    assert m["false_ticket_days_per_100_unit_months"] == 0  # all its days are within the episode +- grace
    never_closed = ticket_metrics(_tickets(("a", 0, 29)), episodes, lost, n_unit_months=100.0)
    assert never_closed["n_false"] == 1 and never_closed["false_ticket_days_per_100_unit_months"] == 30 - 9
    # with a re-opening cap every 5 days, the tickets opening on days 10 and 15 are true; 10 detects
    alarms = pd.DataFrame(True, index=DAYS, columns=pd.Index(["a"]))
    capped = ticket_metrics(tickets_from_alarms(alarms, max_days=5), episodes, lost, n_unit_months=100.0)
    assert capped["recall"] == 1 and capped["ttd_median"] == 0 and capped["n_false"] == 4


def test_ttd_statistics() -> None:
    episodes = _episodes(*[(f"u{k}", "level", 0.2, 0, 25) for k in range(5)])
    units = tuple(f"u{k}" for k in range(5))
    lost = _lost(units, **{u: (0, 25) for u in units})
    tickets = _tickets(("u0", 1, 2), ("u1", 3, 3), ("u2", 8, 9), ("u3", 20, 21))  # u4 undetected
    m = ticket_metrics(tickets, episodes, lost)
    assert m["ttd_median"] == pytest.approx(5.5)
    assert m["ttd_p90"] == pytest.approx(np.percentile([1, 3, 8, 20], 90))
    assert m["share_ttd_le_7"] == pytest.approx(2 / 5)
    assert m["share_ttd_le_30"] == pytest.approx(4 / 5)
    assert m["n_detected"] == 4 and m["recall"] == 0.8
    assert m["share_ttd_le_7_depth_10-33"] == m["share_ttd_le_7"]


def test_default_exposure_counts_units_and_days() -> None:
    m = ticket_metrics(_tickets(("a", 0, 0)), _episodes(), _lost())
    assert m["unit_months"] == pytest.approx(2 * 30 / (365.25 / 12))
    assert m["false_tickets_per_100_unit_months"] == pytest.approx(100 / m["unit_months"])
    assert math.isnan(m["recall"]) and math.isnan(m["ewr"]) and m["n_episodes"] == 0
    assert ticket_metrics(_tickets(), _episodes(), _lost())["false_tickets_per_100_unit_months_lo"] == 0


def test_burn_in_episodes_and_tickets_are_excluded() -> None:
    episodes = _episodes(("a", "outage", 1.0, 5, 19), ("b", "outage", 1.0, 15, 19), ("b", "outage", 1.0, 0, 3))
    lost = _lost(a=(5, 19), b=(15, 19))
    lost.iloc[0:4, 1] = 1.0
    tickets = _tickets(("a", 2, 3), ("a", 12, 19), ("b", 17, 19))
    m = ticket_metrics(tickets, episodes, lost, monitor_start=DAYS[10], lag=0)
    # a (onset 5) and the early b episode started in the burn-in; the a ticket opening on day 2 is dropped
    assert m["n_burn_in"] == 2 and m["n_episodes"] == 1 and m["n_tickets"] == 2
    assert m["n_false"] == 0  # the a ticket opening on day 12 is on a real (burn-in) episode
    assert m["ttd_median"] == 2 and m["recall"] == 1
    assert m["ewr"] == pytest.approx(3 / 5)
    assert m["unit_months"] == pytest.approx(2 * 20 / (365.25 / 12))


def test_depth_bins_split_at_10_and_33_percent() -> None:
    rows = [("a", "partial", 0.05, 0, 9), ("b", "outage", 1.0, 0, 9), ("c", "bypass", 1 / 3, 0, 9)]
    episodes = _episodes(*rows, ("d", "partial", 0.2, 0, 9))
    lost = _lost(("a", "b", "c", "d"), a=(0, 9), b=(0, 9), c=(0, 9), d=(0, 9))
    m = ticket_metrics(_tickets(("b", 4, 9), ("c", 0, 9)), episodes, lost)
    assert m["n_episodes_depth_le10"] == 1 and m["n_episodes_depth_10-33"] == 1 and m["n_episodes_depth_ge33"] == 2
    assert m["recall_depth_ge33"] == 1 and m["recall_depth_10-33"] == 0
    assert m["ttd_median_depth_ge33"] == 2
    only_deep = ticket_metrics(_tickets(), episodes.iloc[1:2], lost)
    assert not any(key.endswith("le10") for key in only_deep)  # empty bins are omitted


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tickets": pd.DataFrame(columns=["u", "o", "c"])}, "tickets must have"),
        ({"episodes": pd.DataFrame(columns=["unit"])}, "episodes must have"),
    ],
)
def test_ticket_metrics_rejects_bad_input(kwargs: dict, match: str) -> None:
    args: dict[str, Any] = {"tickets": _tickets(), "episodes": _episodes(), "lost_energy": _lost()} | kwargs
    with pytest.raises(ValueError, match=match):
        ticket_metrics(**args)


# ─── synthetic episodes ─────────────────────────────────


def test_synthetic_episodes_layout_and_depth() -> None:
    fleet = make_synthetic_episodes(n_units=50, faulty_share=0.1, noise=0.05, seed=3)
    assert list(fleet.X.columns.get_level_values(0).unique()) == ["Values"]
    assert len(fleet.episodes) == 5 and fleet.episodes["unit"].is_unique
    assert (fleet.episodes["cls"] == "level").all()
    assert set(fleet.episodes["depth"].round(6)) == {0.05, 0.1, 0.15, 0.25}  # cycling covers every delta
    for row in _rows(fleet.episodes):
        span = fleet.X.index[(fleet.X.index >= row.onset) & (fleet.X.index <= row.end)]
        assert 7 <= len(span) <= 60 or row.end == fleet.X.index[-1]
        ratio = fleet.X["Values"].loc[span, row.unit] / fleet.clean_energy.loc[span, row.unit]
        assert np.allclose(ratio, 1 - row.depth)
        assert fleet.y.loc[span, row.unit].all()
    assert fleet.y.sum().sum() == sum(
        ((fleet.X.index >= r.onset) & (fleet.X.index <= r.end)).sum() for r in _rows(fleet.episodes)
    )
    pd.testing.assert_frame_equal(fleet.lost_energy, fleet.clean_energy - fleet.X["Values"])
    assert fleet.fleet.c.max() > 0


def test_synthetic_episodes_reproducible_and_heterogeneous() -> None:
    a, b = make_synthetic_episodes(seed=1), make_synthetic_episodes(seed=1)
    pd.testing.assert_frame_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.episodes, b.episodes)
    assert not a.X.equals(make_synthetic_episodes(seed=2).X)
    spread = [make_synthetic_episodes(heterogeneity=h).X_clean.mean().std() for h in (0.0, 0.5)]
    assert spread[1] > 5 * spread[0]


def _residual(fleet: EpisodeFleet) -> pd.DataFrame:
    values = fleet.X_clean["Values"]
    return values.div(values.median(axis=1), axis=0) - 1


def test_synthetic_noise_is_relative_autocorrelated_and_heavy_tailed() -> None:
    default = _residual(make_synthetic_episodes(n_steps=730))
    assert default.stack().std() == pytest.approx(0.05, rel=0.1)  # relative noise, whatever the weather
    assert default.apply(lambda r: r.autocorr()).mean() == pytest.approx(0.5, abs=0.05)
    assert default.stack().kurt() > 1.5  # t(4) tails
    iid = _residual(make_synthetic_episodes(n_steps=730, rho=0.0, df=None))
    assert abs(iid.apply(lambda r: r.autocorr()).mean()) < 0.05
    assert abs(iid.stack().kurt()) < 0.3


@pytest.mark.parametrize(
    ("kwargs", "match"), [({"duration": (10, 5)}, "low > high"), ({"depths": (5,), "noise": 0.2}, "< 1")]
)
def test_synthetic_episodes_reject_bad_ranges(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_synthetic_episodes(**kwargs)


# ─── PV episodes ─────────────────────────────────────────


def test_pv_episodes_without_faults_reproduce_x(pv: pd.DataFrame) -> None:
    fleet = inject_pv_episodes(pv, faulty_share=0.0, fleet_soiling=False)
    pd.testing.assert_frame_equal(fleet.X, pv)
    pd.testing.assert_frame_equal(fleet.X_clean, pv)
    assert not fleet.y.to_numpy().any() and fleet.episodes.empty
    assert list(fleet.episodes.columns) == EPISODE_COLUMNS
    assert (fleet.lost_energy.to_numpy() == 0).all()


def test_pv_episodes_reproducible(pv: pd.DataFrame) -> None:
    a, b = inject_pv_episodes(pv, seed=4), inject_pv_episodes(pv, seed=4)
    pd.testing.assert_frame_equal(a.X, b.X)
    pd.testing.assert_frame_equal(a.episodes, b.episodes)
    assert not a.episodes.equals(inject_pv_episodes(pv, seed=5).episodes)
    # episodes do not depend on fleet soiling
    pd.testing.assert_frame_equal(a.episodes, inject_pv_episodes(pv, seed=4, fleet_soiling=False).episodes)


def test_pv_episodes_share_classes_and_labels(pv: pd.DataFrame) -> None:
    fleet = inject_pv_episodes(pv, faulty_share=0.05, seed=2)
    episodes = fleet.episodes
    assert len(episodes) == round(0.05 * 152) and episodes["unit"].is_unique
    counts = episodes["cls"].value_counts()
    assert set(counts.index) == {"bypass", "outage", "partial", "soiling_unit", "shading"}
    assert counts.max() - counts.min() <= 1  # classes cycle
    faulty_units = fleet.lost_energy.columns[(fleet.lost_energy > 0).any()]
    assert set(faulty_units) == set(episodes["unit"])
    rel = fleet.lost_energy / fleet.clean_energy
    np.testing.assert_array_equal(fleet.y.to_numpy(), rel.to_numpy() >= 0.01 - 1e-12)
    for row in _rows(episodes):
        labelled = fleet.y.index[fleet.y[row.unit]]
        assert labelled[0] == row.onset and labelled[-1] == row.end
    pd.testing.assert_frame_equal(fleet.lost_energy, fleet.clean_energy - fleet.X["Values"])


@pytest.mark.parametrize("cls", ["bypass", "outage", "partial", "soiling_unit", "shading"])
def test_pv_episode_class_shapes(pv: pd.DataFrame, cls: PVEpisodeClass) -> None:
    fleet = inject_pv_episodes(pv, faulty_share=0.1, classes=(cls,), fleet_soiling=False, seed=1)
    rel = fleet.lost_energy / fleet.clean_energy
    for row in _rows(fleet.episodes):
        loss = rel.loc[row.onset : row.end, row.unit]
        if cls == "bypass":
            assert row.depth in (1 / 3, 2 / 3) and np.allclose(loss, row.depth)
        elif cls == "outage":
            assert np.allclose(loss, 1) and (fleet.X["Values"].loc[row.onset : row.end, row.unit] == 0).all()
        elif cls == "partial":
            assert 0.05 <= row.depth <= 0.3 and np.allclose(loss, row.depth)
        elif cls == "soiling_unit":
            assert (np.diff(loss.to_numpy()) > 0).all() and loss.iloc[-1] <= row.depth + 1e-12
        else:
            shaded = loss[loss > 0]
            assert shaded.between(0.1, 0.4).all() and row.depth == pytest.approx(shaded.mean())
            assert (loss == 0).any() or len(loss) < 5  # intermittent
        days = (row.end.normalize() - row.onset.normalize()).days
        assert days < 60  # repaired (or cleaned) within 60 days


def test_pv_fleet_soiling_is_common_and_unlabelled(pv: pd.DataFrame) -> None:
    fleet = inject_pv_episodes(pv, faulty_share=0.0, seed=3)
    assert not fleet.y.to_numpy().any() and (fleet.lost_energy.to_numpy() == 0).all()
    soiling = 1 - fleet.X["Values"] / pv["Values"]
    soiled = (soiling > 0).all(axis=1)
    assert soiled.sum() >= 20  # at least one ramp of >= 20 days on every module
    assert soiling.to_numpy().max() <= 0.06 * 1.25 + 1e-12
    pd.testing.assert_frame_equal(fleet.X, fleet.X_clean)


def test_pv_yields_are_recomputed(pv: pd.DataFrame) -> None:
    fleet = inject_pv_episodes(pv, faulty_share=0.05, classes=("outage",), fleet_soiling=False)
    unit = fleet.episodes["unit"].iloc[0]
    string = [u for u in fleet.y.columns if u.rsplit(".", 1)[0] == unit.rsplit(".", 1)[0]]
    energy = fleet.X["Values"][string]
    expected = (energy.div(energy.sum(axis=1), axis=0) * 10 * len(string)).fillna(0)
    pd.testing.assert_frame_equal(fleet.X["Yields"][string], expected)


def test_pv_episodes_bad_input(pv: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Values"):
        inject_pv_episodes(pv[["Yields"]])
    with pytest.raises(ValueError, match="low > high"):
        inject_pv_episodes(pv, duration=(30, 7))
    with pytest.raises(ValidationError):
        inject_pv_episodes(pv, faulty_share=0.6)
    with pytest.raises(ValidationError):
        inject_pv_episodes(pv, classes=("bogus",))  # ty: ignore[invalid-argument-type]
    assert list(inject_pv_episodes(pv[["Values"]]).X.columns.get_level_values(0).unique()) == ["Values"]


def test_episode_fleet_rejects_inconsistent_parts() -> None:
    fleet = make_synthetic_episodes(n_units=5, n_steps=20)
    parts = fleet.model_dump()
    with pytest.raises(ValidationError, match="X_clean"):
        EpisodeFleet(**parts | {"X_clean": fleet.X.iloc[1:]})
    with pytest.raises(ValidationError, match="time x unit"):
        EpisodeFleet(**parts | {"lost_energy": fleet.lost_energy.iloc[:, 1:]})
    with pytest.raises(ValidationError, match=">= 0"):
        EpisodeFleet(**parts | {"lost_energy": -1 - fleet.lost_energy})
    with pytest.raises(ValidationError, match="columns"):
        EpisodeFleet(**parts | {"episodes": fleet.episodes.drop(columns="cls")})
    with pytest.raises(ValidationError, match="extra"):
        EpisodeFleet(**parts | {"c": 1})


def test_inject_stress_episodes_ramps_steps_and_unlabelled_seasonal_pattern():
    import numpy as np
    import pandas as pd

    from anomalydetection.episodes import inject_stress_episodes

    idx = pd.date_range("2019-01-01", periods=730, freq="D")
    units = [f"1.1.{i}" for i in range(1, 31)]
    X = pd.concat({"Values": pd.DataFrame(5.0, index=idx, columns=units)}, axis=1)
    ep = inject_stress_episodes(X, n_ramp=3, n_long=3, n_seasonal=4, seed=1)
    assert set(ep.episodes["cls"]) == {"ramp", "long"} and len(ep.episodes) == 6
    # the seasonal pattern lives in X_clean only: no label, no lost energy, but lower winter energy
    seasonal = [u for u in units if (ep.X_clean["Values"][u] < 5.0).any()]
    assert len(seasonal) == 4 and not ep.y[seasonal].any().any()
    assert np.allclose(ep.lost_energy[seasonal].to_numpy(), 0.0)
    assert (ep.X_clean["Values"].loc["2019-07", seasonal] == 5.0).all().all()
    # a ramp keeps its loss to the end of data
    ramp = ep.episodes.query("cls == 'ramp'").iloc[0]
    assert ep.y[ramp["unit"]].iloc[-1]
    assert inject_stress_episodes(X, n_ramp=3, n_long=3, n_seasonal=4, seed=1).episodes.equals(ep.episodes)
