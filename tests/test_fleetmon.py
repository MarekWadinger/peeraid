from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.special import ndtri

from anomalydetection.episodes import DAYS_PER_MONTH
from anomalydetection.fleetmon import (
    CHANNELS,
    MERGED,
    FleetMonitorResult,
    _channel_stats,
    _innovations,
    _loop,
    _merge,
    fleet_monitor,
)
from anomalydetection.ratecontrol import rate_control

T, N, H = 900, 24, 400
DAYS = pd.date_range("2020-01-01", periods=T, freq="D")
UNITS = [f"s{i // 8}.{i % 8}" for i in range(N)]
OUTAGE = (500, 560)  # s0.0: zero energy
RAMP = 420  # s1.0: slow loss from this day (anchor / yoy), then an outage
FAST_ON_RAMP = (700, 730)


def _frame(y: np.ndarray, index: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    return pd.DataFrame(y, index=index[: len(y)], columns=pd.MultiIndex.from_product([["Values"], UNITS[: y.shape[1]]]))


def _yields(seed: int = 0, slopes: np.ndarray | None = None) -> np.ndarray:
    """Daily yields: seasonal x weather common factor, 1 % unit noise, optional per-unit linear drift (per year)."""
    rng = np.random.default_rng(seed)
    day = np.arange(T)
    common = (5 + 3 * np.sin(2 * np.pi * day / 365.25)) * rng.uniform(0.3, 1.0, T)
    y = common[:, None] * (1 + 0.01 * rng.standard_normal((T, N)))
    if slopes is not None:
        y *= 1 + np.outer(day / 365.25, slopes)
    return y


@pytest.fixture(scope="module")
def faulty() -> np.ndarray:
    y = _yields()
    y[OUTAGE[0] : OUTAGE[1], 0] = 0.0
    y[RAMP:, 8] *= 1 - 0.0004 * (np.arange(RAMP, T) - RAMP)
    y[FAST_ON_RAMP[0] : FAST_ON_RAMP[1], 8] = 0.0
    return y


@pytest.fixture(scope="module")
def result(faulty: np.ndarray) -> FleetMonitorResult:
    return fleet_monitor(_frame(faulty), DAYS[H], 5.0)


def _openings(alarms: pd.DataFrame) -> np.ndarray:
    a = alarms.to_numpy()
    return (a & ~np.vstack([np.zeros((1, a.shape[1]), dtype=bool), a[:-1]])).sum(axis=1)


# ─── Causality and NaN handling ──────────────────────────


def test_monitor_is_strictly_causal(faulty: np.ndarray, result: FleetMonitorResult) -> None:
    cut = 650
    y = faulty.copy()
    rng = np.random.default_rng(1)
    y[cut + 1 :] *= rng.uniform(0.2, 1.5, size=y[cut + 1 :].shape)
    y[cut + 1 : cut + 40, 3] = np.nan
    other = fleet_monitor(_frame(y), DAYS[H], 5.0)
    rows = slice(0, cut + 1 - H)
    for name in result.alarms:
        pd.testing.assert_frame_equal(result.alarms[name].iloc[rows], other.alarms[name].iloc[rows])
        pd.testing.assert_frame_equal(result.stats[name].iloc[rows], other.stats[name].iloc[rows])
    pd.testing.assert_frame_equal(result.k.iloc[rows], other.k.iloc[rows])
    assert not result.alarms["fast"].iloc[cut + 1 - H :].equals(other.alarms["fast"].iloc[cut + 1 - H :])


def test_missing_days_give_nan_statistics(faulty: np.ndarray) -> None:
    y = faulty.copy()
    y[600:620, 5] = np.nan
    res = fleet_monitor(_frame(y), DAYS[H], 5.0)
    for ch in CHANNELS:
        assert res.stats[ch].iloc[600 - H : 620 - H, 5].isna().all()


def test_loop_holds_state_on_nan_days() -> None:
    z = np.zeros((40, 4))
    z[5:20, 0] = -20.0
    z[10:30, 0] = np.nan  # gap inside the fault, then clear days
    alarms, _, _ = _loop(z, 5.0, 3.0, 2.0, 8.0, 0.5, n=3, off_delay=7)
    assert alarms[7:30, 0].all()  # opened on the 3rd valid day, held through the gap
    assert alarms[30:36, 0].all() and not alarms[37:, 0].any()  # closes after 7 valid clear days


def test_innovations_hold_state_over_missing_rows() -> None:
    rng = np.random.default_rng(2)
    c = 0.01 * rng.standard_normal((120, 5))
    gap = np.full((120 + 15, 5), np.nan)
    keep = np.r_[0:60, 75:135]
    gap[keep] = c
    e_gap, e = _innovations(gap, 30), _innovations(c, 30)
    np.testing.assert_array_equal(e_gap[keep], e)
    assert np.isnan(e[:14]).all() and np.isfinite(e[14:]).all()


def test_innovation_reacts_to_a_step_and_then_adapts() -> None:
    rng = np.random.default_rng(3)
    c = 0.01 * rng.standard_normal((200, 5))
    c[100:, 0] -= 0.3
    e = _innovations(c, 30)
    assert e[100, 0] < -10
    assert np.abs(e[150:, 0]).max() < 6  # the rolling median has absorbed the step


def test_yoy_is_undefined_until_a_year_exists() -> None:
    res = fleet_monitor(_frame(_yields()), DAYS[100], 5.0)
    yoy = res.stats["yoy"]
    assert yoy.loc[yoy.index < DAYS[0] + pd.Timedelta(days=365)].isna().all().all()
    assert yoy.loc[yoy.index > DAYS[0] + pd.Timedelta(days=400)].notna().mean().mean() > 0.7


# ─── Load bound ──────────────────────────────────────────


@pytest.mark.parametrize("scheme", ["split", "merge"])
def test_load_bound_identity_per_loop(faulty: np.ndarray, result: FleetMonitorResult, scheme: str) -> None:
    res = result if scheme == "split" else fleet_monitor(_frame(faulty), DAYS[H], 5.0, scheme="merge")
    for name, rep in res.loops.items():
        assert rep.excess == pytest.approx((rep.k_end - rep.k_start - rep.lower_clip) / rep.eta)
        assert rep.n_open == int((res.tickets["channel"] == name).sum())
        r_star = rep.budget / (100 * DAYS_PER_MONTH)
        steps = _openings(res.alarms[name]) - r_star * res.stats[name].notna().sum(axis=1).to_numpy()
        cum = np.r_[0.0, np.cumsum(steps)]
        worst = max(cum[t] - cum[:t].min() for t in range(1, len(cum)))  # max over windows [s, t]
        assert worst <= rep.bound
        k = res.k[name].to_numpy()
        assert (k >= 2.0).all() and (k <= 8.0 + rep.eta * N).all()


def test_loop_without_off_delay_is_rate_control() -> None:
    rng = np.random.default_rng(4)
    z = rng.standard_t(3, size=(500, 30))
    z[rng.random(z.shape) < 0.05] = np.nan
    z[100:300, :6] -= 6.0
    alarms, ks, rep = _loop(z, 5.0, 3.0, 2.0, 8.0, 0.5, n=3, off_delay=1)
    frame = pd.DataFrame(z)
    ref, ref_k, eta = rate_control(frame, frame.notna(), 5.0)
    np.testing.assert_array_equal(alarms, ref.to_numpy())
    np.testing.assert_allclose(ks, ref_k.to_numpy())
    assert rep.eta == pytest.approx(eta)


# ─── Escalation and detectability ────────────────────────


def test_fast_fault_escalates_on_a_unit_with_an_open_slow_ticket(result: FleetMonitorResult) -> None:
    unit = UNITS[8]
    t0 = DAYS[FAST_ON_RAMP[0]]
    assert result.alarms["anchor"].loc[t0 - pd.Timedelta(days=1), unit]  # slow ticket already open
    mine = result.tickets[result.tickets["unit"] == unit]
    fast = mine[(mine["channel"] == "fast") & (mine["open"] >= t0)]
    assert len(fast) and fast["open"].min() <= t0 + pd.Timedelta(days=6)
    items = result.work_items[result.work_items["unit"] == unit]
    covering = items[(items["open"] <= t0) & (items["close"] >= t0)]
    assert len(covering) == 1 and {"anchor", "fast"} <= set(covering["channels"].iloc[0].split(","))


def test_deep_outage_opens_within_the_on_delay(result: FleetMonitorResult) -> None:
    rep = result.loops["fast"]
    z = result.stats["fast"][UNITS[0]]
    start = DAYS[OUTAGE[0]]
    valid = z.loc[start:].dropna()
    assert (valid.iloc[:3] < -(8.0 + rep.eta * N)).all()  # below -k_max - eta N on the first valid days
    fast = result.tickets[(result.tickets["unit"] == UNITS[0]) & (result.tickets["channel"] == "fast")]
    assert fast["open"].min() == valid.index[2]  # opened on the 3rd valid day (n = 3)


def test_detectability_below_k_max_regardless_of_other_faults() -> None:
    rng = np.random.default_rng(5)
    n_units = 24
    z = rng.standard_normal((400, n_units))
    z[50:400, 1:8] = -7.0  # other persistent faults push k up
    _, _, rep = _loop(z, 5.0, 3.0, 2.0, 8.0, 0.5, n=3, off_delay=7)
    eta_n = rep.eta * n_units
    z[200:, 0] = -(8.0 + eta_n + 0.01)
    z[201, 0] = np.nan
    alarms, ks, _ = _loop(z, 5.0, 3.0, 2.0, 8.0, 0.5, n=3, off_delay=7)
    assert (ks <= 8.0 + eta_n).all()
    assert ks[203] < 8.0 and not alarms[202, 0] and alarms[203, 0]  # 3rd valid day of the deficit


def test_saturated_loop_blocks_openings() -> None:
    z = np.zeros((10, 5))
    z[:, 0] = -50.0
    alarms, ks, rep = _loop(z, 5.0, 8.0, 2.0, 8.0, 0.5, n=1, off_delay=1)
    assert ks[0] == 8.0 and not alarms[0].any()  # k at k_max: no opening although z < -k
    assert ks[1] < 8.0 and alarms[1:, 0].all() and rep.n_open == 1  # k fell below k_max: opens at once


def test_deep_priority_opens_while_saturated_without_feedback() -> None:
    z = np.zeros((10, 5))
    z[:, 0] = -50.0
    z[1, 0] = np.nan  # a gap inside the run: the n-th VALID day counts
    blocked, _, _ = _loop(z, 5.0, 8.0, 2.0, 8.0, 0.5, n=3, off_delay=1, fixed=True)
    alarms, ks, rep = _loop(z, 5.0, 8.0, 2.0, 8.0, 0.5, n=3, off_delay=1, fixed=True, deep=True)
    assert not blocked.any()  # L_fm: a saturated loop never opens
    assert not alarms[:3, 0].any() and alarms[3:, 0].all() and not alarms[:, 1:].any()
    assert rep.n_deep == 1 and rep.n_open == 0 and (ks == 8.0).all()


def test_deep_priority_never_charges_a_deep_unit_below_k_max() -> None:
    z = np.array([[-5.0, 0, 0, 0], [-5.0, -3, 0, 0]])  # opponent's C2: unit 0 deep while k = k_min < k_max
    _, ks_fm, rep_fm = _loop(z, 5.0, 2.0, 2.0, 4.0, 0.5, n=1, off_delay=1)
    alarms, ks, rep = _loop(z, 5.0, 2.0, 2.0, 4.0, 0.5, n=1, off_delay=1, deep=True)
    assert ks_fm[1] >= 4.0 and rep_fm.n_open == 1  # charged: the cut jumps to k_max and blocks unit 1
    assert ks[1] == 2.0 and rep.n_deep == 1 and rep.n_open == 1 and alarms[1, :2].all()


# ─── Fleet-relative slow channels ────────────────────────


def test_common_drift_cancels_exactly_in_yoy_and_anchor() -> None:
    rng = np.random.default_rng(6)
    c = pd.DataFrame(0.01 * rng.standard_normal((T, N)), index=DAYS)
    c.iloc[rng.random((T, N)) < 0.05] = np.nan
    drift = pd.Series(-0.0003 * np.arange(T) + 0.02 * np.sin(np.arange(T) / 30), index=DAYS)
    base = _channel_stats(c, H, ("yoy", "anchor"), 30, 30)
    moved = _channel_stats(c.add(drift, axis=0), H, ("yoy", "anchor"), 30, 30)
    for ch in ("yoy", "anchor"):
        np.testing.assert_allclose(moved[ch], base[ch], atol=1e-9)
        assert np.isfinite(base[ch][-100:]).mean() > 0.9


def test_healthy_unit_drifting_with_its_group_is_not_flagged() -> None:
    order = np.random.default_rng(7).permutation(np.arange(1, N))
    slopes = np.empty(N)
    slopes[1:] = 0.05 * ndtri((order - 0.5) / N)  # every unit drifts: the healthy spread is 5 % per year
    slopes[0] = -0.05  # one spread below the median, steadily
    y = _yields(slopes=slopes)
    res = fleet_monitor(_frame(y), DAYS[H], 5.0, channels=("yoy", "anchor"), groups="fleet")
    assert UNITS[0] not in set(res.tickets["unit"])
    assert (res.stats["anchor"][UNITS[0]].dropna() > -2.0).all()
    # its raw drift from the frozen reference is far above its own slow-level noise floor
    r = y[:, 0] / np.median(y, axis=1) - 1
    level = pd.Series(r, index=DAYS).rolling("30D", min_periods=10).median()
    noise = 1.4826 * (level.iloc[:H] - level.iloc[:H].rolling(60).mean()).abs().median()
    assert level.iloc[-1] - level.iloc[:H].median() < -10 * noise


# ─── Schemes and arguments ───────────────────────────────


@pytest.mark.parametrize("merge", ["evalue", "min"])
def test_merge_scheme_runs_one_loop_and_detects(faulty: np.ndarray, merge: Literal["evalue", "min"]) -> None:
    res = fleet_monitor(_frame(faulty), DAYS[H], 5.0, scheme="merge", merge=merge)
    assert set(res.loops) == {MERGED} and set(res.tickets["channel"]) == {MERGED}
    assert set(res.stats) == {*CHANNELS, MERGED}
    hit = res.tickets[(res.tickets["unit"] == UNITS[0]) & (res.tickets["open"] >= DAYS[OUTAGE[0]])]
    assert hit["open"].min() <= DAYS[OUTAGE[0] + 10]


def test_merged_statistics() -> None:
    z = np.array([[-3.0, 1.0, np.nan], [-1.0, np.nan, np.nan]])
    one = _merge({"fast": z}, {"fast": 1.0}, "min", 0.5)
    np.testing.assert_allclose(one[:, :2], np.minimum(z[:, :2], 0.0))
    assert np.isnan(one[0, 2])
    two = _merge({"fast": z, "yoy": np.full_like(z, 0.0)}, {"fast": 0.5, "yoy": 0.5}, "min", 0.5)
    assert two[0, 0] > -3.0 and two[0, 2] == 0.0  # Bonferroni: weaker than the single-channel z
    e = _merge({"fast": z, "yoy": np.full_like(z, -3.0)}, {"fast": 0.5, "yoy": 0.5}, "evalue", 0.5)
    assert e[0, 0] < e[0, 1] <= 0.0


def test_split_weights_and_warm_start(faulty: np.ndarray) -> None:
    res = fleet_monitor(_frame(faulty), DAYS[H], 5.0, split=(1.0, 0.0, 0.0), warm=False, off_delay=1)
    assert set(res.loops) == {"fast"} and res.loops["fast"].budget == 5.0 and res.loops["fast"].k_start == 3.0
    short = fleet_monitor(_frame(faulty[: H + 60]), DAYS[20], 5.0, channels=("anchor",), k0=4.0)
    assert short.loops["anchor"].k_start == 4.0  # too little history for the warm start


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"split": (0.5, 0.5)}, "split"),
        ({"split": (0.5, 0.2, 0.2)}, "split"),
        ({"channels": ("fast", "fast")}, "distinct"),
        ({"k_min": 9.0}, "k_min"),
        ({"history_end": DAYS[0]}, "history_end"),
        ({"history_end": "2030-01-01"}, "history_end"),
    ],
)
def test_invalid_arguments(faulty: np.ndarray, kwargs: dict, match: str) -> None:
    args: dict[str, Any] = {"history_end": DAYS[H], "budget": 5.0} | kwargs
    with pytest.raises(ValueError, match=match):
        fleet_monitor(_frame(faulty[:500]), **args)


def test_naive_history_end_on_a_tz_aware_index(faulty: np.ndarray) -> None:
    naive = fleet_monitor(_frame(faulty), DAYS[H], 5.0, channels=("fast",))
    aware = fleet_monitor(_frame(faulty, DAYS.tz_localize("UTC")), "2021-02-04", 5.0, channels=("fast",))
    assert aware.alarms["fast"].index[0] == DAYS[H].tz_localize("UTC")
    np.testing.assert_array_equal(aware.alarms["fast"].to_numpy(), naive.alarms["fast"].to_numpy())


def test_rejects_bad_types_and_order(faulty: np.ndarray) -> None:
    with pytest.raises(ValidationError):
        fleet_monitor(_frame(faulty), DAYS[H], -1.0)
    with pytest.raises(ValidationError):
        fleet_monitor(_frame(faulty), DAYS[H], 5.0, channels=("slow",))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="sorted"):
        fleet_monitor(_frame(faulty).iloc[::-1], DAYS[H], 5.0)
