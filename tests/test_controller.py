import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from anomalydetection import fleetmon
from anomalydetection.controller import (
    STATISTICS,
    WARM_MIN_DAYS,
    LoopReport,
    Saturation,
    Statistic,
    _loop,
    _tickets,
    _warm_k,
    aci,
    conformal_pid,
    fleet_score,
    gain_for_slack,
    gaussian_cut,
    open_loop,
    pid_csat,
    slack_months,
    target_rate,
    ticket_controller,
    window_margin,
)
from anomalydetection.episodes import DAYS_PER_MONTH
from anomalydetection.peer import conformal_peer, peers_leloux, rule_xy

MODES: tuple[Saturation, ...] = ("block", "deep", "project")
ROOT = Path(__file__).resolve().parents[1]


# ─── Frozen copy of fleetmon's loop before the move (byte-identity reference) ─


def _ref_loop(z, budget, k0, k_min, k_max, gain, n, off_delay, fixed=False, deep=False):
    T, N = z.shape
    r_star = budget / (100 * DAYS_PER_MONTH)
    eta = gain / (r_star * N * DAYS_PER_MONTH)
    k = k_start = min(max(k0, k_min), k_max)
    cnt = np.zeros(N, dtype=int)
    dcnt = np.zeros(N, dtype=int)
    clear = np.zeros(N, dtype=int)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    ks = np.zeros(T)
    n_open, n_deep, exposure, lower = 0, 0, 0.0, 0.0
    for t, row in enumerate(z):
        ks[t] = k
        valid = ~np.isnan(row)
        cond = valid & (row < -k)
        cnt = np.where(valid, np.where(cond, cnt + 1, 0), cnt)
        hold = valid & (row < -min(k, k_max)) if deep else cond
        clear = np.where(alarm & valid, np.where(hold, 0, clear + 1), clear)
        if deep:
            dcnt = np.where(valid, np.where(valid & (row < -k_max), dcnt + 1, 0), dcnt)
            deep_opened = ~alarm & (dcnt >= n)
            opened = ~alarm & (cnt >= n) & (k < k_max) & ~deep_opened
            n_deep += int(deep_opened.sum())
            opened_any = opened | deep_opened
        else:
            opened = opened_any = ~alarm & (cnt >= n) & (k < k_max)
        alarm = (alarm & (clear < off_delay)) | opened_any
        clear = np.where(alarm, clear, 0)
        out[t] = alarm
        o, n_t = int(opened.sum()), float(valid.sum())
        n_open, exposure = n_open + o, exposure + n_t
        if not fixed:
            raw = k + eta * (o - r_star * n_t)
            k = max(k_min, raw)
            lower += k - raw
    report = LoopReport(
        budget=budget, eta=eta, k_start=k_start, k_end=k, n_open=n_open, exposure=exposure,
        excess=n_open - r_star * exposure, lower_clip=lower, bound=(k_max - k_min) / eta + N, n_deep=n_deep,
    )  # fmt: skip
    return out, ks, report


def _ref_warm_k(z_hist, budget, k0, k_min, k_max, n, off_delay):
    if int((~np.isnan(z_hist)).any(axis=1).sum()) < WARM_MIN_DAYS:
        return k0
    r_star = budget / (100 * DAYS_PER_MONTH)

    def rate(k):
        rep = _ref_loop(z_hist, budget, k, k_min, k_max, 1.0, n, off_delay, fixed=True)[2]
        return rep.n_open / rep.exposure

    lo, hi = k_min, k_max
    if rate(lo) <= r_star:
        return lo
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rate(mid) <= r_star else (mid, hi)
    return hi


# ─── Fixtures ──────────────────────────────────────────────


def _scores(seed: int = 0, T: int = 400, N: int = 30, burst: bool = True) -> pd.DataFrame:
    """Robust-z-like scores with faults: two long deep runs, a burst of 10 units, 3 % missing."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, N))
    z[50:120, 0] -= 12.0
    z[200:260, 1] -= 4.0
    if burst:
        z[150:180, 5:15] -= 9.0
    z[rng.random((T, N)) < 0.03] = np.nan
    return pd.DataFrame(z, index=pd.date_range("2021-01-01", periods=T, freq="D"), columns=[f"u{i}" for i in range(N)])


def _fleet(seed: int = 0, T: int = 520, N: int = 24) -> pd.DataFrame:
    """PV-like fleet frame (json_to_df layout): season x weather, 1 % noise, five faulty units."""
    rng = np.random.default_rng(seed)
    day = np.arange(T)
    common = (5 + 3 * np.sin(2 * np.pi * day / 365.25)) * rng.uniform(0.3, 1.0, T)
    y = common[:, None] * (1 + 0.01 * rng.standard_normal((T, N)))
    y[300:330, 0] = 0.0  # outage
    y[250:, 8] *= 1 - 0.002 * np.clip(day[250:] - 250, 0, None)  # ramp
    y[350:, 3] *= 0.85  # step
    y[400:470, 5] *= 0.75  # 25 % loss (rule_xy minor)
    y[420:425, 12] *= 0.5  # short deep dip
    y[rng.random((T, N)) < 0.02] = np.nan
    units = [f"s{i // 8}.{i % 8}" for i in range(N)]
    return pd.DataFrame(
        y,
        index=pd.date_range("2020-01-01", periods=T, freq="D"),
        columns=pd.MultiIndex.from_product([["Values"], units]),
    )


H_DAYS = 200


@pytest.fixture(scope="module")
def fleet() -> pd.DataFrame:
    return _fleet()


def _e15():
    path = ROOT / "experiments" / "daily_z_baselines.py"
    spec = importlib.util.spec_from_file_location("experiments.daily_z_baselines", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ─── Move from fleetmon: byte-identical ───────────────────


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_moved_loop_is_byte_identical_to_the_original(deep: bool, fixed: bool) -> None:
    z = _scores(1).to_numpy()
    args = (z, 5.0, 3.0, 2.0, 6.0, 0.5, 3, 7)
    a, k, rep = _loop(*args, fixed=fixed, deep=deep)
    a0, k0, rep0 = _ref_loop(*args, fixed=fixed, deep=deep)
    assert a.tobytes() == a0.tobytes() and k.tobytes() == k0.tobytes()
    assert rep.model_dump() == rep0.model_dump()


def test_moved_warm_start_is_identical_and_fleetmon_uses_the_moved_code() -> None:
    z = _scores(2).to_numpy()
    assert _warm_k(z, 5.0, 3.0, 2.0, 8.0, 3, 7) == _ref_warm_k(z, 5.0, 3.0, 2.0, 8.0, 3, 7)
    bisected = _warm_k(z, 5.0, 3.0, 0.2, 8.0, 3, 7)  # rate(k_min) > r*: bisection
    assert 0.2 < bisected < 8.0 and bisected == _ref_warm_k(z, 5.0, 3.0, 0.2, 8.0, 3, 7)
    assert _warm_k(z[:10], 5.0, 3.3, 2.0, 8.0, 3, 7) == 3.3  # too short: k0
    assert fleetmon._loop is _loop and fleetmon._warm_k is _warm_k and fleetmon.LoopReport is LoopReport


def test_loop_rejects_deep_with_project() -> None:
    with pytest.raises(ValueError, match="exclusive"):
        _loop(np.zeros((3, 3)), 5.0, 3.0, 2.0, 8.0, 0.5, 3, 7, deep=True, project=True)


def test_ticket_controller_block_matches_the_original_loop() -> None:
    z = _scores(3)
    res = ticket_controller(z, 5.0, saturation="block", warm_history=_scores(4))
    start = _ref_warm_k(_scores(4).to_numpy(), 5.0, 3.0, 2.0, 8.0, 3, 7)
    a0, k0, rep0 = _ref_loop(z.to_numpy(), 5.0, start, 2.0, 8.0, 0.5, 3, 7)
    np.testing.assert_array_equal(res.alarms.to_numpy(), a0)
    np.testing.assert_array_equal(res.daily["k"].to_numpy(), k0)
    assert res.report.n_charged == rep0.n_open and res.report.bound_a_priori == rep0.bound


def test_fast_plug_in_with_the_controller_is_fleet_monitor(fleet: pd.DataFrame) -> None:
    end = fleet.index[H_DAYS]
    score = fleet_score(fleet, "fast", end)
    res = ticket_controller(score.monitor, 5.0, saturation="block", warm_history=score.history)
    ref = fleetmon.fleet_monitor(fleet, end, 5.0, channels=("fast",))
    pd.testing.assert_frame_equal(score.monitor, ref.stats["fast"], check_names=False)
    np.testing.assert_array_equal(res.alarms.to_numpy(), ref.alarms["fast"].to_numpy())
    np.testing.assert_array_equal(res.daily["k"].to_numpy(), ref.k["fast"].to_numpy())
    assert (score.n, score.off_delay, score.default_cut) == (3, 7, 3.0)


# ─── Causality and NaN hold ───────────────────────────────


@pytest.mark.parametrize("mode", MODES)
def test_controller_is_causal(mode: Saturation) -> None:
    z = _scores(5)
    other = z.copy()
    other.iloc[300:] = np.random.default_rng(9).normal(-5, 3, other.iloc[300:].shape)
    a, b = ticket_controller(z, 5.0, saturation=mode), ticket_controller(other, 5.0, saturation=mode)
    pd.testing.assert_frame_equal(a.alarms.iloc[:300], b.alarms.iloc[:300])
    pd.testing.assert_frame_equal(a.daily.iloc[:300], b.daily.iloc[:300])
    assert not a.alarms.iloc[300:].equals(b.alarms.iloc[300:])


@pytest.mark.parametrize("statistic", STATISTICS)
def test_fleet_scores_are_causal(fleet: pd.DataFrame, statistic: Statistic) -> None:
    cut = 380
    other = fleet.copy()
    rng = np.random.default_rng(3)
    other.iloc[cut + 1 :] = other.iloc[cut + 1 :].to_numpy() * rng.uniform(0.2, 1.5, other.iloc[cut + 1 :].shape)
    end = fleet.index[H_DAYS]
    a, b = fleet_score(fleet, statistic, end), fleet_score(other, statistic, end)
    pd.testing.assert_frame_equal(a.history, b.history)
    rows = slice(0, cut + 1 - H_DAYS)
    pd.testing.assert_frame_equal(a.monitor.iloc[rows], b.monitor.iloc[rows])
    assert not a.monitor.iloc[cut + 1 - H_DAYS :].equals(b.monitor.iloc[cut + 1 - H_DAYS :])


@pytest.mark.parametrize("mode", MODES)
def test_controller_holds_state_on_nan_days(mode: Saturation) -> None:
    z = np.zeros((40, 4))
    z[5:20, 0] = -20.0
    z[10:30, 0] = np.nan
    frame = pd.DataFrame(z, index=pd.date_range("2021-01-01", periods=40, freq="D"))
    res = ticket_controller(frame, 5.0, saturation=mode, k_max=30.0)
    a = res.alarms.to_numpy()
    assert a[7:30, 0].all() and a[30:36, 0].all() and not a[37:, 0].any()
    assert (res.daily["exposure"].iloc[10:30] == 3).all()


@pytest.mark.parametrize("method", ["open_loop", "aci", "conformal_pid"])
def test_baselines_hold_state_on_nan_days(method: str) -> None:
    z = np.zeros((40, 4))
    z[5:20, 0] = -20.0
    z[10:30, 0] = np.nan
    z[12:14] = np.nan  # a NaN-only day holds every state
    frame = pd.DataFrame(z, index=pd.date_range("2021-01-01", periods=40, freq="D"))
    if method == "aci":
        res = aci(frame, 5.0, gamma=1e-6)  # a large step drives alpha <= 0 (k = inf) and closes the ticket
    else:
        res = {"open_loop": open_loop, "conformal_pid": conformal_pid}[method](frame, 5.0)
    a = res.alarms.to_numpy()
    assert a[7:30, 0].all() and a[30:36, 0].all() and not a[37:, 0].any()
    assert res.daily["k"].iloc[13] == res.daily["k"].iloc[14]  # no update after the NaN-only day 12, 13


# ─── Identity, bounds, deep, projection ───────────────────


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("budget", [2.0, 10.0])
def test_excess_identity_and_window_bound(mode: Saturation, budget: float) -> None:
    res = ticket_controller(_scores(6), budget, saturation=mode, k_max=6.0, warm_history=_scores(7, burst=False))
    rep = res.report
    assert rep.identity_error is not None and rep.identity_error < 1e-8
    assert window_margin(res) <= 1e-9
    assert rep.excess <= (rep.bound or math.inf) + 1e-9
    if mode == "project":
        assert rep.bound_a_priori is None and rep.eta is not None
        assert rep.bound == pytest.approx((6.0 - 2.0 + rep.upper_clip) / rep.eta)
    else:
        assert rep.upper_clip == 0 and rep.bound_a_priori is not None


@pytest.mark.parametrize("mode", MODES)
def test_window_margin_equals_brute_force(mode: Saturation) -> None:
    res = ticket_controller(_scores(8, T=120, N=12), 10.0, saturation=mode, k_max=5.0)
    rep, d = res.report, res.daily
    assert rep.eta is not None and rep.k_max is not None and rep.k_min is not None
    x = (d["charged"] - rep.r_star * d["exposure"]).to_numpy()
    up = d["upper_clip"].to_numpy() / rep.eta
    o_run = np.maximum.accumulate(np.maximum(x, 0))
    slack = (rep.k_max - rep.k_min) / rep.eta
    best = -math.inf
    for e in range(len(x)):
        for s in range(e + 1):
            rhs = slack + (up[s : e + 1].sum() if mode == "project" else o_run[e])
            best = max(best, x[s : e + 1].sum() - rhs)
    assert window_margin(res) == pytest.approx(best, abs=1e-9)


def test_deep_opening_is_never_charged_c2_matrix() -> None:
    """Examiner's counterexample C2 (commit f3ee4c9): z = [[-5,0,0,0],[-5,-3,0,0]], k_min 2, k_max 4, n 1."""
    z = pd.DataFrame([[-5.0, 0, 0, 0], [-5.0, -3.0, 0, 0]], index=pd.date_range("2021-01-01", periods=2, freq="D"))
    res = ticket_controller(z, 5.0, saturation="deep", k0=3.0, k_min=2.0, k_max=4.0, n=1)
    assert res.report.n_deep == 1 and res.report.n_charged == 1
    assert res.alarms.iloc[1, 1]  # unit 1 is ticketed: the deep opening did not raise the cut
    assert res.daily["k"].iloc[1] < 3.0
    assert res.daily["charged"].tolist() == [0, 1] and res.daily["deep"].tolist() == [1, 0]


def test_projected_loop_never_blocks_and_block_does() -> None:
    rng = np.random.default_rng(10)
    z = pd.DataFrame(rng.standard_normal((300, 30)), index=pd.date_range("2021-01-01", periods=300, freq="D"))
    z.iloc[100:105, :] = -9.0  # fleet-wide burst: the cut hits k_max
    for j in range(10):  # then one new deep run per day, opening on its 3rd day
        z.iloc[150 + j : 160 + j, j] = -9.0
    proj = ticket_controller(z, 2.0, saturation="project", k_max=5.0)
    block = ticket_controller(z, 2.0, saturation="block", k_max=5.0)
    sat_p = proj.daily["k"] >= 5.0
    assert proj.daily.loc[sat_p, "opened"].sum() >= 9  # opens while at k_max
    assert proj.daily["k"].max() <= 5.0 and proj.report.upper_clip > 0
    sat_b = block.daily["k"] >= 5.0
    assert sat_b.sum() > 60 and block.daily.loc[sat_b, "opened"].sum() == 0
    assert not block.alarms.iloc[150:170, :10].any().any()  # locked out
    assert proj.alarms.iloc[[152 + j for j in range(10)], range(10)].to_numpy().diagonal().all()
    assert proj.report.saturated_days == int(sat_p.sum())


@pytest.mark.parametrize("mode", ["deep", "project"])
def test_runs_below_k_max_open_on_their_nth_day_whatever_k(mode: Saturation) -> None:
    z = _scores(11)
    z.iloc[100:400, 20:30] = -5.0  # keeps the loop saturated
    z.iloc[200:205, 2] = -9.0  # a deep run: open on day 202
    z.iloc[199, 2] = 0.0
    res = ticket_controller(z, 2.0, saturation=mode, k_max=6.0)
    assert res.alarms.iloc[202, 2]


def test_saturation_modes_and_slack_helpers() -> None:
    assert slack_months(0.5, 2.0, 8.0) == 12.0
    assert gain_for_slack(12.0, 2.0, 8.0) == 0.5
    with pytest.raises(ValueError):
        slack_months(0.5, 8.0, 2.0)
    with pytest.raises(ValueError):
        gain_for_slack(1.0, 3.0, 3.0)
    res = ticket_controller(_scores(12), 5.0, saturation="deep", gain=0.25, k_min=2.0, k_max=6.0)
    assert res.report.slack_months == 16.0
    eta = res.report.eta
    assert eta is not None
    # slack in tickets = slack_months x budgeted tickets per month (B N / 100)
    assert (6.0 - 2.0) / eta == pytest.approx(16.0 * 5.0 * 30 / 100)
    assert target_rate(5.0) == 5.0 / (100 * DAYS_PER_MONTH)


def test_controller_input_checks() -> None:
    z = _scores(13)
    with pytest.raises(ValueError, match="k_min"):
        ticket_controller(z, 5.0, saturation="block", k_min=5.0, k_max=4.0)
    with pytest.raises(ValueError, match="columns"):
        ticket_controller(z, 5.0, saturation="block", warm_history=z.iloc[:, :3])
    with pytest.raises(ValueError, match="sorted"):
        ticket_controller(z.iloc[::-1], 5.0, saturation="block")
    with pytest.raises(ValueError, match="ticket_controller"):
        window_margin(open_loop(z, 5.0))


def test_window_margin_on_an_empty_run() -> None:
    z = _scores(13).iloc[:0]
    assert window_margin(ticket_controller(z, 5.0, saturation="block")) == 0.0


# ─── Baselines ────────────────────────────────────────────


def test_ticket_machine_equals_the_fixed_projected_loop() -> None:
    z = _scores(14).to_numpy()
    out, rec = _tickets(z, 2.5, 3, 7, lambda *_: 2.5)
    a, k, rep = _loop(z, 5.0, 2.5, -math.inf, math.inf, 0.5, 3, 7, fixed=True, project=True)
    np.testing.assert_array_equal(out, a)
    assert rec["opened"].sum() == rep.n_open


def test_open_loop_cuts(fleet: pd.DataFrame) -> None:
    z, hist = _scores(15), _scores(16, burst=False)
    gauss = open_loop(z, 5.0)
    assert gauss.daily["k"].eq(gaussian_cut(5.0)).all() and gaussian_cut(5.0) == pytest.approx(-ndtri(target_rate(5.0)))
    warm = open_loop(z, 5.0, cut="history", warm_history=hist)
    assert warm.report.k_start == _warm_k(hist.to_numpy(), 5.0, gaussian_cut(5.0), 2.0, 8.0, 3, 7)
    short = open_loop(z, 5.0, cut="history", warm_history=hist.iloc[:5])
    assert short.report.k_start == gaussian_cut(5.0)  # history too short: Gaussian cut
    assert open_loop(z, 5.0, cut=4.0).report.k_end == 4.0
    with pytest.raises(ValueError, match="warm_history"):
        open_loop(z, 5.0, cut="history")
    with pytest.raises(ValueError, match="k_min"):
        open_loop(z, 5.0, cut="history", warm_history=hist, k_min=9.0)
    assert gauss.report.bound is None and gauss.report.n_open == len(gauss.tickets)


def _tiny(rows: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=pd.date_range("2021-01-01", periods=len(rows), freq="D"))


def test_aci_update_on_a_hand_computed_case() -> None:
    z = _tiny([[-2.0, 0.0], [np.nan, np.nan], [0.0, 0.0]])
    res = aci(z, 5.0, gamma=0.05, target=0.1, n=1, off_delay=1)
    # alpha_1 = 0.1; day 1 err = 1/2 -> alpha = 0.1 + 0.05 (0.1 - 0.5) = 0.08; day 2 NaN: hold; day 3 err 0 -> 0.085
    np.testing.assert_allclose(res.daily["alpha"], [0.1, 0.08, 0.08])
    np.testing.assert_allclose(res.daily["k"], -ndtri(np.array([0.1, 0.08, 0.08])))
    assert res.report.k_end == pytest.approx(-ndtri(0.085))
    assert res.report.point_error == pytest.approx(0.4 - 0.1)
    assert res.report.point_bound == pytest.approx((0.9 + 0.05) / 0.05)
    assert res.alarms.iloc[0, 0] and not res.alarms.iloc[0, 1]


def test_aci_levels_outside_the_unit_interval_give_infinite_cuts() -> None:
    z = _tiny([[0.0, 0.0]] * 3 + [[-1.0, -1.0]] * 2)
    low = aci(z, 5.0, gamma=1.0, target=0.5, n=1, off_delay=1)  # day 1 all clear: alpha 0.5 -> 1.0 (k = -inf)
    assert low.daily["k"].iloc[1] == -math.inf and low.alarms.iloc[1].all()
    high = aci(_tiny([[-9.0, -9.0]] * 3), 5.0, gamma=1.0, target=0.5, n=1, off_delay=1)
    assert high.daily["k"].iloc[1] == math.inf and not high.alarms.iloc[1].any()


def test_aci_history_reference_uses_the_empirical_quantile() -> None:
    hist = _tiny([[float(v), float(v)] for v in range(-10, 10)] * 2)
    z = _tiny([[0.0, 0.0], [-9.5, 0.0]])
    res = aci(z, 5.0, gamma=0.01, target=0.1, reference="history", warm_history=hist, n=1, off_delay=1)
    pool = np.sort(-hist.to_numpy().ravel())
    assert res.daily["k"].iloc[0] == np.quantile(pool, 0.9, method="inverted_cdf")
    with pytest.raises(ValueError, match="warm_history"):
        aci(z, 5.0, reference="history")
    with pytest.raises(ValueError, match="no valid"):
        aci(z, 5.0, reference="history", warm_history=hist * np.nan)
    edge = aci(z, 5.0, gamma=20.0, target=0.5, reference="history", warm_history=hist, n=1, off_delay=1)
    assert edge.daily["k"].iloc[1] == -math.inf  # alpha 0.5 + 20 * 0.5 >= 1
    deep = aci(_tiny([[-20.0, -20.0]] * 2), 5.0, gamma=1.0, target=0.5, reference="history", warm_history=hist)
    assert deep.daily["k"].iloc[1] == math.inf  # alpha 0.5 + (0.5 - 1) = 0


def test_target_levels_are_checked() -> None:
    z = _scores(17)
    with pytest.raises(ValueError, match="target level"):
        aci(z, 4000.0)  # r* > 1
    with pytest.raises(ValueError, match="target level"):
        conformal_pid(z, 4000.0)


def test_conformal_pid_update_on_a_hand_computed_case() -> None:
    z = _tiny([[-2.0, 0.0], [-1.5, 0.0], [np.nan, np.nan], [0.0, 0.0]])
    res = conformal_pid(z, 5.0, lr=0.5, k_i=1.0, c_sat=1.0, k0=1.0, target=0.1, n=1, off_delay=1)
    # t=1: err 0.5, k_P = 1 + 0.5 * 0.4 = 1.2, E = 0.4, r_1 = 0 (log 1 = 0)
    # t=2: -1.5 < -1.2: err 0.5, k_P = 1.4, E = 0.8, I = tan(0.8 ln 2 / 2)
    # NaN-only day: hold; t=3: err 0, k_P = 1.35, E = 0.7, I = tan(0.7 ln 3 / 3)
    i2 = math.tan(0.8 * math.log(2) / 2)
    np.testing.assert_allclose(res.daily["k"], [1.0, 1.2, 1.4 + i2, 1.4 + i2])
    np.testing.assert_allclose(res.daily["k_p"], [1.0, 1.2, 1.4, 1.4])
    assert res.report.k_end == pytest.approx(1.35 + math.tan(0.7 * math.log(3) / 3))
    assert res.report.point_error == pytest.approx(0.7)
    assert res.alarms.iloc[1, 0]


def test_conformal_pid_saturates_to_infinity_and_matched_defaults() -> None:
    z = _tiny([[-2.0, -2.0]] * 3 + [[-50.0, -50.0]])
    res = conformal_pid(z, 5.0, lr=0.01, k_i=1.0, c_sat=0.01, k0=1.0, target=0.1, n=1, off_delay=1)
    assert res.daily["k"].iloc[2] == math.inf and not res.alarms.iloc[2].any()
    quantile_only = conformal_pid(z, 5.0, lr=0.01, k_i=0.0, k0=1.0, target=0.1, n=1, off_delay=1)
    assert (quantile_only.daily["k_i"] == 0).all()
    adaptive = conformal_pid(z, 5.0, lr=0.1, lr_window=2, k_i=0.0, k0=1.0, target=0.1, n=1, off_delay=1)
    # eta_1 = 0.1 * max(s over the last 2 days) = 0.1 * 2; k = 1 + 0.2 * 0.9
    assert adaptive.daily["k"].iloc[1] == pytest.approx(1.0 + 0.2 * 0.9)
    matched = conformal_pid(_scores(18), 5.0, k_i=0.0)
    step = 0.5 / (target_rate(5.0) * DAYS_PER_MONTH)
    d = matched.daily
    err = d["exceed"].iloc[0] / d["exposure"].iloc[0]
    assert d["k"].iloc[1] == pytest.approx(gaussian_cut(5.0) + step * (err - target_rate(5.0)))
    assert pid_csat(365, 0.01) == pytest.approx(2 / math.pi * (1 - 1 / math.log(365)))


# ─── Plug-in equivalence with the original rules ──────────


def _rule_alarms(score, cut: float | None = None) -> pd.DataFrame:
    return open_loop(
        score.monitor, 1.0, cut=score.default_cut if cut is None else cut, n=score.n, off_delay=score.off_delay
    ).alarms


def test_daily_z_plug_in_equals_e15_daily_z(fleet: pd.DataFrame) -> None:
    hist, mon = fleet.iloc[:H_DAYS], fleet.iloc[H_DAYS:]
    for budget in (1.0, 20.0):
        score = fleet_score(fleet, "daily_z", fleet.index[H_DAYS], budget=budget)
        original = _e15().daily_z(hist, mon, budget=budget)
        assert original.to_numpy().any()
        np.testing.assert_array_equal(_rule_alarms(score).to_numpy(), original.to_numpy())
        assert score.default_cut == gaussian_cut(budget)


def test_leloux_plug_in_equals_peers_leloux(fleet: pd.DataFrame) -> None:
    hist, mon = fleet.iloc[:H_DAYS], fleet.iloc[H_DAYS:]
    score = fleet_score(fleet, "leloux", fleet.index[H_DAYS])
    assert (score.default_cut, score.n, score.off_delay) == (3.0, 3, 1)
    for k in (3.0, 6.0):
        original = peers_leloux(hist, mon, threshold=k)
        assert original.to_numpy().any()
        np.testing.assert_array_equal(_rule_alarms(score, k).to_numpy(), original.to_numpy())


def test_rule_xy_plug_in_equals_rule_xy(fleet: pd.DataFrame) -> None:
    hist, mon = fleet.iloc[:H_DAYS], fleet.iloc[H_DAYS:]
    score = fleet_score(fleet, "rule_xy", fleet.index[H_DAYS])
    assert (score.default_cut, score.n, score.off_delay) == (0.2, 1, 1)
    for x in (0.2, 0.1):
        original = rule_xy(hist, mon, threshold=x)
        assert original.to_numpy().any()
        np.testing.assert_array_equal(_rule_alarms(score, x).to_numpy(), original.to_numpy())


def test_conformal_rank_plug_in_equals_conformal_peer(fleet: pd.DataFrame) -> None:
    hist, mon = fleet.iloc[:H_DAYS], fleet.iloc[H_DAYS:]
    score = fleet_score(fleet, "conformal_rank", fleet.index[H_DAYS], budget=10.0)
    original = conformal_peer(hist, mon, budget=10.0).to_numpy()
    assert original.any()
    defined = score.monitor.notna().to_numpy()
    assert defined.mean() > 0.99
    # where T is defined the alarms are equal; where it is not, the original shows no alarm (the score holds)
    np.testing.assert_array_equal(_rule_alarms(score).to_numpy()[defined], original[defined])
    assert not original[~defined].any()
    assert score.default_cut == pytest.approx(-ndtri(target_rate(10.0)))


def test_fleet_score_input_checks(fleet: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sorted"):
        fleet_score(fleet.iloc[::-1], "daily_z", fleet.index[H_DAYS])
    with pytest.raises(ValueError, match="history_end"):
        fleet_score(fleet, "daily_z", fleet.index[0])
    local = fleet.tz_localize("UTC")
    score = fleet_score(local, "leloux", "2020-07-19")
    assert len(score.history) == H_DAYS
