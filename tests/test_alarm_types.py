"""The decoupled alarm types on tiny inline daily fleets: one test group per type."""

import numpy as np
import pandas as pd

from anomalydetection.alarm_types import data_alarms, fleet_wide_events, slow_loss_reports, unit_alarm_episodes

W, N_HIST, N = 20, 40, 5


def _fleet(n_days: int = 120, n_units: int = 8, factor: dict[str, np.ndarray] | None = None, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n_days)
    weather = 5.0 + rng.uniform(0, 3, n_days)
    cols = [f"1.1.{k}" for k in range(n_units)]
    y = pd.DataFrame({c: weather * (1 + rng.normal(0, 0.005, n_days)) for c in cols}, index=idx)
    for u, f in (factor or {}).items():
        y[u] = y[u] * f
    y.columns = pd.MultiIndex.from_product([["Values"], y.columns])
    return y


def _ep(X: pd.DataFrame) -> pd.DataFrame:
    return unit_alarm_episodes(X.iloc[:N_HIST], X.iloc[N_HIST:], window=W, n=N)


def _factor(start: int, stop: int, level: float) -> np.ndarray:
    f = np.ones(120)
    f[start:stop] = level
    return f


def test_outage_two_day_zero_opens_outage_only() -> None:
    ep = _ep(_fleet(factor={"1.1.2": _factor(70, 72, 0.0)}))
    assert list(ep["type"]) == ["outage"]
    assert ep["unit"].iloc[0] == "1.1.2" and ep["open"].iloc[0] == pd.Timestamp("2021-01-01") + pd.Timedelta(days=70)


def test_outage_closes_when_unit_recovers() -> None:
    ep = _ep(_fleet(factor={"1.1.2": _factor(70, 72, 0.0)}))
    assert ep["close"].iloc[0] == pd.Timestamp("2021-01-01") + pd.Timedelta(days=72)


def test_persistent_step_opens_persistent_not_outage() -> None:
    ep = _ep(_fleet(factor={"1.1.3": _factor(70, 120, 0.8)}))
    assert set(ep["type"]) == {"persistent"} and (ep["unit"] == "1.1.3").all()


def test_clean_fleet_has_no_unit_alarms() -> None:
    assert _ep(_fleet()).empty


def test_no_alarm_opens_in_warm_up() -> None:
    X = _fleet(factor={"1.1.2": _factor(2, 4, 0.0)})
    ep = unit_alarm_episodes(X.iloc[:N_HIST], X.iloc[N_HIST:], window=W, n=N)
    assert ep.empty


def test_slow_loss_ramp_is_reported_and_clean_unit_is_not() -> None:
    f = np.ones(120)
    f[N_HIST:] = 1 - 0.3 * np.minimum(np.arange(120 - N_HIST) / 60, 1.0)
    X = _fleet(factor={"1.1.4": f})
    rep = slow_loss_reports(X.iloc[:N_HIST], X.iloc[N_HIST:])
    assert rep.loc[rep["unit"] == "1.1.4", "report"].any()
    assert not rep.loc[rep["unit"] != "1.1.4", "report"].any()
    assert (rep["month_end"] > X.index[N_HIST - 1]).all()


def test_slow_loss_clean_fleet_has_no_report() -> None:
    X = _fleet()
    assert not slow_loss_reports(X.iloc[:N_HIST], X.iloc[N_HIST:])["report"].any()


def test_fleet_wide_event_folds_simultaneous_openings() -> None:
    factor = {f"1.1.{k}": _factor(70, 72, 0.0) for k in range(3)}  # 3 of 8 units, same day
    X = _fleet(factor=factor)
    ep = _ep(X)
    events, folded = fleet_wide_events(ep, [str(u) for u in X["Values"].columns])
    assert len(events) == 1 and events["n_unit_alarms"].iloc[0] == 3 and len(folded) == 3


def test_fleet_wide_event_ignores_a_single_unit() -> None:
    X = _fleet(factor={"1.1.2": _factor(70, 72, 0.0)})
    events, folded = fleet_wide_events(_ep(X), [str(u) for u in X["Values"].columns])
    assert events.empty and folded.empty


def test_data_alarm_needs_two_consecutive_missing_days() -> None:
    X = _fleet()
    X.iloc[10, 0] = np.nan  # one day only
    X.iloc[30:34, 1] = np.nan  # four days
    a = data_alarms(X)
    assert list(a["unit"]) == ["1.1.1"]
    assert a["open"].iloc[0] == X.index[31] and a["close"].iloc[0] == X.index[34]


def test_data_alarm_silent_when_peers_are_missing_too() -> None:
    X = _fleet()
    X.iloc[30:34, :] = np.nan  # whole fleet missing: a fleet problem, not a unit one
    assert data_alarms(X).empty


def test_outage_inside_an_open_persistent_alarm_is_a_new_outage_alarm_but_not_a_new_simple_rule_opening() -> None:
    """Pins the v6 discrepancy (recall 0.36 combined vs 0.80 outage type on Hill of Towie): the simple rule has one
    alarm state per unit, so a zero day inside an already-open persistent alarm opens nothing; the outage type has its
    own state and opens."""
    from anomalydetection.simple_rule import simple_rule_episodes

    f = np.ones(120)
    f[60:] = 0.8  # persistent loss from day 60, opens a few days later
    f[90:92] = 0.0  # two zero days inside it
    X = _fleet(factor={"1.1.3": f})
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]
    zero_day = X.index[90]
    combined = simple_rule_episodes(h, m, window=W, n=N, d_small=0.05, d_big=0.5)
    types = unit_alarm_episodes(h, m, window=W, n=N)
    assert list(combined["rule"]) == ["persistent"]  # nothing opens at the zero days
    assert ((types["type"] == "outage") & (types["open"] == zero_day)).sum() == 1


def test_frozen_baseline_latches_high_after_excursion_and_rolling_recovers() -> None:
    """T13's behaviour in miniature: a unit 70 % above its peers for a stretch, then back at parity. The persistent
    alarm cannot close (x stays < -d_small against the high baseline), the baseline is frozen, so it never learns parity
    again and the outage flag fires on every later day. A rolling baseline recovers. A design latch."""
    from anomalydetection.simple_rule import _simulate

    rng = np.random.default_rng(0)
    d = rng.normal(0, 0.1, (700, 1))
    d[100:190] += 0.7
    for freeze in (True, False):
        _, _, x, b = _simulate(d, 100, 90, 0.5, 0.05, 7, freeze=freeze)
        late_out = int((x[400:, 0] < -0.5).sum())
        if freeze:
            assert b[-1, 0] > 0.6 and late_out > 250
        else:
            assert abs(b[-1, 0]) < 0.1 and late_out == 0


def test_split_baselines_each_type_uses_its_own_baseline() -> None:
    """Variant D: outage from the rolling run, persistent from the frozen run. The excursion fleet makes the two
    baselines disagree on both types, so the equalities below are not vacuous."""
    f = np.ones(400)
    f[100:190] = 1.7
    X = _fleet(n_days=400, factor={"1.1.3": f})
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]

    def ep(**kw):
        return unit_alarm_episodes(h, m, window=W, n=N, **kw)

    def of(df: pd.DataFrame, kind: str) -> pd.DataFrame:
        return df[df["type"] == kind].reset_index(drop=True)

    frozen, rolling = ep(baseline="frozen"), ep(baseline="rolling")
    split = ep(outage_baseline="rolling", persistent_baseline="frozen")
    assert not of(frozen, "outage").equals(of(rolling, "outage"))
    assert not of(frozen, "persistent").equals(of(rolling, "persistent"))
    pd.testing.assert_frame_equal(of(split, "outage"), of(rolling, "outage"), check_dtype=False)
    pd.testing.assert_frame_equal(of(split, "persistent"), of(frozen, "persistent"), check_dtype=False)


def test_split_baselines_default_equals_baseline_argument() -> None:
    f = np.ones(400)
    f[100:190] = 1.7
    X = _fleet(n_days=400, factor={"1.1.3": f})
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]
    for base in ("frozen", "rolling"):
        a = unit_alarm_episodes(h, m, window=W, n=N, baseline=base)
        b = unit_alarm_episodes(h, m, window=W, n=N, outage_baseline=base, persistent_baseline=base)
        pd.testing.assert_frame_equal(a, b)


def _outage_fleet() -> pd.DataFrame:
    f = np.ones(120)
    f[[70, 71, 73, 74]] = 0.0
    return _fleet(factor={"1.1.2": f})


def test_off_delay_bridges_a_one_day_recovery_and_closes_after_m_clear_days() -> None:
    X = _outage_fleet()
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]
    day = pd.Timestamp("2021-01-01")
    base = unit_alarm_episodes(h, m, window=W, n=N)
    delayed = unit_alarm_episodes(h, m, window=W, n=N, off_delay=3)
    assert (base["type"] == "outage").sum() == 2
    out = delayed[delayed["type"] == "outage"]
    assert len(out) == 1 and out["open"].iloc[0] == day + pd.Timedelta(days=70)
    assert out["close"].iloc[0] == day + pd.Timedelta(days=77)


def test_off_delay_one_and_no_gate_equal_the_default() -> None:
    X = _outage_fleet()
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]
    a = unit_alarm_episodes(h, m, window=W, n=N)
    b = unit_alarm_episodes(h, m, window=W, n=N, off_delay=1, clip_quantile=None)
    pd.testing.assert_frame_equal(a, b)


def test_clip_gate_skips_outage_rule_on_near_rated_days_and_holds_state() -> None:
    X = _outage_fleet()
    h, m = X.iloc[:N_HIST], X.iloc[N_HIST:]
    day = pd.Timestamp("2021-01-01")
    peer = X.xs("Values", level=0, axis=1).median(axis=1)
    ratio = peer / peer.iloc[:N_HIST].max()
    # a gate that covers every day: the rule never evaluates, so no outage opens
    assert unit_alarm_episodes(h, m, window=W, n=N, clip_quantile=0.01).query("type == 'outage'").empty
    # a gate covering only day 70 (and any other day at least as bright): that day cannot open the alarm
    q = float(min(ratio.iloc[70] * 0.999, 1.0))
    assert ratio.iloc[70] >= q
    ep = unit_alarm_episodes(h, m, window=W, n=N, clip_quantile=q).query("type == 'outage'")
    assert day + pd.Timedelta(days=70) not in set(ep["open"])
