"""Tests of the evidence-merging detector (anomalydetection.evidence)."""

import numpy as np
import pandas as pd
import pytest

from anomalydetection.evidence import channel_pvalues, evidence_merge, merge_alarms, resolution_window
from anomalydetection.peer import DAYS_PER_MONTH, conformal_peer


def _fleet(n_groups: int = 6, per_group: int = 8, days: int = 500, seed: int = 0) -> pd.DataFrame:
    """Grouped fleet: weather x per-unit noise, unit names '<group>.<k>' (string groups)."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-01-01", periods=days, freq="D")
    weather = 1 + 0.5 * rng.random(days)
    units = [f"{g:02d}.{k:02d}" for g in range(n_groups) for k in range(per_group)]
    y = weather[:, None] * (1 + 0.03 * rng.standard_normal((days, len(units))))
    return pd.concat({"Values": pd.DataFrame(y, index=index, columns=units)}, axis=1)


def _split(X: pd.DataFrame, n: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    return X.iloc[:n], X.iloc[n:]


def test_peer_channel_only_equals_conformal_peer() -> None:
    hist, mon = _split(_fleet())
    ours = evidence_merge(hist, mon, budget=20.0, channels=("peer",))
    ref = conformal_peer(hist, mon, budget=20.0)
    pd.testing.assert_frame_equal(ours, ref)


def test_group_outage_is_seen_by_group_channel_only() -> None:
    X = _fleet()
    v = X["Values"].copy()
    group = [c for c in v.columns if c.startswith("02.")]
    v.loc[v.index[300:320], group] *= 0.5  # whole group loses half its energy for 20 days
    hist, mon = _split(pd.concat({"Values": v}, axis=1))
    p = channel_pvalues(hist, mon, group_window=200)
    days = mon.index[(mon.index >= v.index[305]) & (mon.index < v.index[320])]
    assert p["group"].loc[days, group].min().min() <= 1 / (6 * 200) + 1e-12  # the most extreme value in the pool
    assert p["peer"].loc[days, group].min().min() > 0.01  # cancelled by the within-group peer median
    alarms = evidence_merge(hist, mon, budget=10.0, channels=("peer", "group"), group_window=200)
    assert alarms.loc[days, group].any().all()


def test_null_alarm_rate_is_within_alpha() -> None:
    hist, mon = _split(_fleet(n_groups=10, per_group=10, days=400, seed=3))
    budget = 100.0
    alarms = evidence_merge(hist, mon, budget=budget, channels=("peer", "group"), window=1, group_window=30)
    alpha = budget / (100 * DAYS_PER_MONTH)
    assert alarms.to_numpy().mean() <= 1.5 * alpha


def test_merge_renormalises_over_defined_channels() -> None:
    index = pd.date_range("2020-01-01", periods=2, freq="D")
    a = pd.DataFrame([[0.3, 0.9], [0.3, 0.9]], index=index, columns=["u", "v"])
    undefined = pd.DataFrame(np.nan, index=index, columns=["u", "v"])
    # with the second channel undefined the first gets the whole alpha
    alarms = merge_alarms({"a": a, "b": undefined}, alpha=0.4)
    assert alarms["u"].all() and not alarms["v"].any()
    # with both defined each gets alpha / 2 = 0.2 < 0.3
    assert not merge_alarms({"a": a, "b": a}, alpha=0.4).to_numpy().any()


def test_seasonal_channel_needs_an_earlier_year() -> None:
    hist, mon = _split(_fleet(days=500))
    p = channel_pvalues(hist, mon)["seasonal"]
    first_year = p.index < hist.index[0] + pd.Timedelta(days=300)
    assert p[first_year].isna().all().all()
    assert p[~first_year].notna().any().any()
    assert (p[~first_year].min().min() > 0) and (p.max().max() <= 1)


def test_single_group_has_no_group_channel() -> None:
    hist, mon = _split(_fleet(n_groups=1, per_group=12))
    assert channel_pvalues(hist, mon)["group"].isna().all().all()


def test_resolution_window() -> None:
    assert resolution_window(1e-3, 20) == 100
    assert resolution_window(0.5, 20) == 30


def test_merge_rejects_unknown_weights() -> None:
    a = pd.DataFrame([[0.1]], index=pd.date_range("2020-01-01", periods=1), columns=["u"])
    with pytest.raises(ValueError):
        merge_alarms({"a": a}, alpha=0.1, weights={"b": 1.0})


def test_operator_feedback_unmasks_a_second_group_fault() -> None:
    X = _fleet(n_groups=8, per_group=6, days=400, seed=1)
    v = X["Values"].copy()
    first = [c for c in v.columns if c.startswith("01.")]
    second = [c for c in v.columns if c.startswith("05.")]
    v.loc[v.index[150:180], first] *= 0.0  # long outage of group 01 fills the bottom of the group pool
    v.loc[v.index[250:265], second] *= 0.0  # later outage of group 05
    truth = pd.DataFrame(False, index=v.index, columns=v.columns)
    truth.loc[v.index[150:180], first] = True
    truth.loc[v.index[250:265], second] = True
    hist, mon = _split(pd.concat({"Values": v}, axis=1))
    days = mon.index[(mon.index >= v.index[250]) & (mon.index < v.index[265])]
    plain = evidence_merge(hist, mon, budget=30.0, channels=("peer", "group"), group_window=300)
    fed = evidence_merge(hist, mon, budget=30.0, channels=("peer", "group"), group_window=300, confirmed=truth)
    assert fed.loc[days, second].sum().sum() > plain.loc[days, second].sum().sum()
    assert fed.loc[days, second].any().all()


def test_feedback_without_faults_changes_nothing() -> None:
    hist, mon = _split(_fleet(seed=4))
    none = pd.DataFrame(False, index=pd.concat([hist, mon]).index, columns=hist["Values"].columns)
    pd.testing.assert_frame_equal(
        evidence_merge(hist, mon, budget=20.0), evidence_merge(hist, mon, budget=20.0, confirmed=none)
    )
