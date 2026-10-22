"""Aligned competitors and scorers (``anomalydetection.competitors``) against hand-computed cases."""

import numpy as np
import pandas as pd
import pytest

from anomalydetection import competitors as cp


def _frame(values: np.ndarray, start: str = "2020-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(values), freq="D")
    cols = pd.MultiIndex.from_product([["Values"], [f"u{i}" for i in range(values.shape[1])]])
    return pd.DataFrame(values, index=idx, columns=cols)


def test_cambron_ewma_first_day_matches_the_hand_computed_limit() -> None:
    # unit u0 alternates +-0.1 around the constant partner u1 = 1: sd (ddof 1) of 40 days = 0.1 sqrt(40 / 39)
    h = np.ones((40, 2))
    h[:, 0] = 1 + 0.1 * np.where(np.arange(40) % 2 == 0, 1, -1)
    m = np.ones((5, 2))
    m[:, 0] = 0.5
    alarms = cp.cambron_ewma(_frame(h), _frame(m, "2020-03-01"))
    sd = 0.1 * np.sqrt(40 / 39)
    limit = -3 * sd * np.sqrt(0.3 / 1.7)
    z1 = 0.3 * (-0.5 - 0.0)  # mean of d over the history is 0 (20 days +0.1, 20 days -0.1)
    assert z1 < limit  # -0.15 < -0.1276: alarm on the first day
    assert alarms["u0"].all()
    assert not alarms["u1"].any()  # u1 has sd 0: limit 0 and z = 0 is not below it


def test_cambron_ewma_ignores_units_without_history() -> None:
    h = np.full((10, 3), np.nan)
    h[:, 0] = 1.0
    out = cp.cambron_ewma(_frame(h), _frame(np.full((3, 3), 0.1), "2020-02-01"))
    assert not out.to_numpy().any()


def test_papatheou_evs_flags_a_deficit_and_keeps_the_healthy_false_rate_low() -> None:
    rng = np.random.default_rng(0)
    T, N = 400, 6
    base = 10 + 3 * np.sin(np.arange(T) / 40.0)
    y = base[:, None] * (1 + 0.02 * rng.standard_normal((T, N)))
    y[320:360, 0] *= 0.6
    X = _frame(y)
    out = cp.papatheou_evs(X.iloc[:250], X.iloc[250:], alpha=0.01)
    assert out["u0"].iloc[70:110].mean() > 0.9  # the fault days (320..359)
    healthy = out.drop(columns="u0").to_numpy().mean()
    assert healthy < 0.05


def test_papatheou_level_moves_the_limit_in_the_right_direction() -> None:
    rng = np.random.default_rng(1)
    y = 10 * (1 + 0.03 * rng.standard_normal((500, 5)))
    X = _frame(y)
    loose = cp.papatheou_evs(X.iloc[:250], X.iloc[250:], alpha=0.2).to_numpy().sum()
    tight = cp.papatheou_evs(X.iloc[:250], X.iloc[250:], alpha=0.001).to_numpy().sum()
    assert loose > tight


def test_ali_robust_z_hand_computed() -> None:
    x = np.ones(25)
    x = np.append(x, 0.4)
    z = cp._ali_robust_z(x, False, 1e9)
    assert np.isnan(z[:20]).all()  # needs 20 retained values
    assert z[20] == pytest.approx(0.0, abs=1e-12)
    assert z[25] == pytest.approx(-(0.4 - 1.0) / (0.0 + 0.02))  # 30: a deficit is positive
    zm = cp._ali_robust_z(np.append(np.ones(25), [0.4, 0.4, 0.4]), True, 5.0)
    assert zm[26] == pytest.approx(30.0)  # masked: 0.4 was not learned, the baseline is unchanged
    long = np.append(np.ones(25), np.full(40, 0.4))
    assert cp._ali_robust_z(long, False, 5.0)[-1] == pytest.approx(0.0, abs=1e-12)  # unmasked: median drifts to 0.4
    assert cp._ali_robust_z(long, True, 5.0)[-1] == pytest.approx(30.0)  # masked: the baseline stays at 1


def test_ali_scores_silent_day_and_alarms() -> None:
    rng = np.random.default_rng(2)
    T, N = 160, 9
    e = 0.5 * (1 + 0.02 * rng.standard_normal((T, N))) * (1 + 0.2 * np.sin(np.arange(T) / 15.0))[:, None]
    e[140:150, 0] = 0.25  # a derate on unit 0
    e[152, 1] = np.nan  # unit 1 is silent on day 152 while 8 peers report
    E = pd.DataFrame(e, index=pd.date_range("2020-01-01", periods=T, freq="D"), columns=[f"u{i}" for i in range(N)])
    score, ok = cp.ali_peer_scores(E, 100)
    assert score.iloc[152, 1] == cp.ALI_SILENT_SCORE
    assert ok.iloc[120:130].to_numpy().all()
    al = cp.ali_peer_alarms(score, ok, 100, alpha=0.01)
    assert al.iloc[40:50, 0].all()  # rows 140..149 of the frame
    assert al.iloc[52, 1]  # the silent day always alarms
    assert al.iloc[:30].to_numpy().mean() < 0.05


def test_ali_leave_one_out_median_excludes_the_unit() -> None:
    T = 30
    e = np.ones((T, 7))
    e[:, 0] = 0.1
    E = pd.DataFrame(e, index=pd.date_range("2020-01-01", periods=T, freq="D"))
    score, _ = cp.ali_peer_scores(E, 25, masked=False)
    # for unit 0 the others are all 1: log((0.1 + .02) / (1 + .02)) is constant -> z = 0 once 20 values exist (MAD 0)
    assert score.iloc[21, 0] == pytest.approx(0.0, abs=1e-9)


def test_zhao_flags_the_low_unit_and_daily_report_lists_it() -> None:
    rng = np.random.default_rng(3)
    y = 1 + 0.01 * rng.standard_normal((40, 10))
    y[:, 4] = 0.3
    out = cp.zhao_outside(_frame(y))
    assert out.iloc[:, 4].mean() > 0.9
    flagged, lai = cp.zhao_daily_report(out, window=10)
    assert flagged.iloc[-1, 4]
    assert flagged.iloc[-1].sum() == 1
    assert lai.iloc[-1, 4] == pytest.approx(1.0)


def test_top_k_accuracy_hand_computed() -> None:
    idx = pd.date_range("2020-01-01", periods=2)
    score = pd.DataFrame([[0.9, 0.8, 0.1, 0.2], [0.1, 0.9, 0.8, 0.7]], index=idx, columns=list("abcd"))
    pos = pd.DataFrame([[True, False, False, False], [False, True, False, False]], index=idx, columns=list("abcd"))
    acc, n = cp.top_k_accuracy(score, pos, 2)
    assert n == 2 and acc == pytest.approx(0.5)  # day 1 top2 = a, b (1 of 2); day 2 top2 = b, c (1 of 2)
    acc1, _ = cp.top_k_accuracy(score, pos, 1)
    assert acc1 == pytest.approx(1.0)


def test_horizon_prf_hand_computed() -> None:
    idx = pd.date_range("2020-01-01", periods=20)
    a = pd.DataFrame(False, index=idx, columns=["x", "y"])
    a.loc["2020-01-08", "x"] = True  # 2 days before the onset of x on 2020-01-10 (hit at horizon 3)
    a.loc["2020-01-02", "y"] = True  # a false positive (y has no episode)
    ep = pd.DataFrame({"unit": ["x"], "onset": [pd.Timestamp("2020-01-10")], "end": [pd.Timestamp("2020-01-12")]})
    r = cp.horizon_prf(a, ep, 3)
    assert r["n_hit"] == 1 and r["n_fp"] == 1
    assert r["precision"] == pytest.approx(0.5)
    assert r["recall"] == pytest.approx(1.0)
    # unit-days outside episodes: 2 x 20 - 3 (x inside) = 37; ahead of the onset (Jan 7..9): 3; healthy = 34
    assert r["fpr"] == pytest.approx(1 / 34)
    assert cp.horizon_prf(a, ep, 1)["recall"] == pytest.approx(0.0)  # the alarm is 2 days ahead, outside horizon 1


def test_nmdd_and_cumulative_false_curve_hand_computed() -> None:
    assert cp.nmdd([0, 2, -1], [4, 4, 4]) == pytest.approx(0.5)
    assert np.isnan(cp.nmdd([], []))
    c = cp.cumulative_false_curve([2, 0, 3], [1.0, 1.0, 1.0], 1.0)  # cumulative 2, 2, 5 against the line 1, 2, 3
    assert c["final_ratio"] == pytest.approx(5 / 3)
    assert c["max_ratio"] == pytest.approx(2.0)  # month 1: 2 against the line 1
    assert c["share_months_above"] == pytest.approx(2 / 3)
