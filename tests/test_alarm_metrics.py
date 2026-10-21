import math

import numpy as np
import pandas as pd
import pytest

from anomalydetection.episodes import EPISODE_COLUMNS, alarm_metrics, episode_prf, tickets_from_alarms

DAYS = pd.date_range("2021-01-01", periods=20, freq="D")


def _case() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unit a: episode days 5-9, alarms on day 2 and 7-11; unit b: episode days 12-14, alarms on days 0-1."""
    alarms = pd.DataFrame(False, index=DAYS, columns=["a", "b"])
    alarms.iloc[[2, 7, 8, 9, 10, 11], 0] = True
    alarms.iloc[[0, 1], 1] = True
    episodes = pd.DataFrame(
        {"unit": ["a", "b"], "cls": ["outage", "outage"], "depth": [1.0, 1.0], "onset": DAYS[[5, 12]],
         "end": DAYS[[9, 14]]},
        columns=EPISODE_COLUMNS,
    )  # fmt: skip
    return alarms, episodes


def test_xu_far_mar_aad_on_a_hand_computed_case() -> None:
    alarms, episodes = _case()
    m = alarm_metrics(alarms, episodes, grace=2)
    # abnormal: a 5-9 (2 unalarmed: 5, 6), b 12-14 (3 unalarmed) -> MAR 5 / 8
    # normal: a outside 5-11 (13 days, 1 alarmed), b outside 12-16 (15 days, 2 alarmed) -> FAR 3 / 28
    assert m["mar"] == pytest.approx(5 / 8) and m["far"] == pytest.approx(3 / 28)
    assert m["aad"] == 2.0 and m["n_delayed"] == 1 and m["n_episodes"] == 2
    assert (m["n_normal"], m["n_abnormal"]) == (28, 8)


def test_xu_metrics_respect_monitor_start_and_observed_days() -> None:
    alarms, episodes = _case()
    observed = pd.DataFrame(True, index=DAYS, columns=["a", "b"])
    observed.iloc[5, 0] = False  # an unobserved abnormal day
    m = alarm_metrics(alarms, episodes, grace=2, observed=observed, monitor_start=DAYS[3])
    assert m["mar"] == pytest.approx(4 / 7)
    # normal from day 3: a 3, 4, 12-19 (10 days, none alarmed); b 3-11, 17-19 (12 days, none)
    assert m["far"] == 0.0 and m["n_normal"] == 22
    late = alarm_metrics(alarms, episodes, monitor_start=DAYS[13])  # both onsets before: no episodes
    assert late["n_episodes"] == 0 and math.isnan(late["mar"]) and math.isnan(late["aad"])
    with pytest.raises(ValueError, match="columns"):
        alarm_metrics(alarms, episodes.drop(columns="cls"))


def test_episode_precision_recall_f1_on_a_hand_computed_case() -> None:
    alarms, episodes = _case()
    tickets = tickets_from_alarms(alarms)
    m = episode_prf(tickets, episodes, grace=2)
    # tickets: a [2], a [7-11] (true), b [0-1]; episodes: a detected, b missed
    assert m["precision"] == pytest.approx(1 / 3) and m["recall"] == 0.5
    assert m["f1"] == pytest.approx(2 * (1 / 3) * 0.5 / (1 / 3 + 0.5))
    assert (m["n_tickets"], m["n_true"], m["n_episodes"], m["n_detected"]) == (3, 1, 2, 1)
    later = episode_prf(tickets, episodes, monitor_start=DAYS[6])  # drops a's episode and two tickets
    assert later["n_tickets"] == 1 and later["n_episodes"] == 1 and later["recall"] == 0.0
    assert later["precision"] == 0.0 and math.isnan(later["f1"])
    empty = episode_prf(tickets.iloc[:0], episodes.iloc[:0])
    assert math.isnan(empty["precision"]) and math.isnan(empty["recall"])
    with pytest.raises(ValueError, match="columns"):
        episode_prf(tickets.drop(columns="close"), episodes)
    with pytest.raises(ValueError, match="columns"):
        episode_prf(tickets, episodes.drop(columns="cls"))
    assert np.isfinite(m["f1"])
