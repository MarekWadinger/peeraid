"""Tests of the SolarEdge case-study helpers (experiments/case_core.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "se_daily.json"


@pytest.fixture(scope="module")
def core():
    spec = importlib.util.spec_from_file_location("case_core_under_test", ROOT / "experiments" / "case_core.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_with_yields_real_data_equals_json_to_df(core):
    from anomalydetection.anomaly_detection import json_to_df

    df = json_to_df(str(DATA))
    out = core.with_yields(df["Values"])
    assert np.allclose(out["Yields"].to_numpy(), df["Yields"].to_numpy(), rtol=1e-9)


def test_competition_rank_ties_counted_including_self(core):
    values = np.array([3, 5, 5, 1])
    assert core.competition_rank(values, 1) == (1, 2)
    assert core.competition_rank(values, 0) == (3, 1)


def _out(core, alarms):
    return core.Out("m", "native", None, alarms, core._tickets_of(alarms))


def test_summarise_counts_openings_and_story_ticket(core):
    idx = pd.date_range("2021-09-01", periods=10)
    units = ["1.3.1", "1.3.2", "1.5.1", "1.6.7"]
    al = pd.DataFrame(False, index=idx, columns=units)
    al.loc[idx[2:5], "1.6.7"] = True
    al.loc[idx[2], ["1.3.1", "1.3.2"]] = True
    flagged = pd.Series(False, index=idx)
    flagged.iloc[2] = True
    m = core.summarise(_out(core, al), idx, units, flagged, ("1.3", "1.5"), "1.6.7", 3)
    assert m["n_open"] == 3
    assert m["share_on_fleet_days"] == 1.0
    assert m["share_hot_strings"] == pytest.approx(2 / 3)
    assert m["open_worst_day"] == 3
    assert m["story"]["n_tickets"] == 1
    assert m["story"]["first_open"] == "2021-09-03"
    assert m["story"]["alarm_days"] == 3
    assert m["story"]["longest_ticket_days"] == 3
    assert m["story"]["rank_alarm_days"] == 1
    assert m["unit_years"] == pytest.approx(10 * 4 / 365.25)


def test_summarise_no_alarms_reports_zero_rate_and_full_tie(core):
    idx = pd.date_range("2021-09-01", periods=5)
    units = ["1.3.1", "1.6.7"]
    al = pd.DataFrame(False, index=idx, columns=units)
    m = core.summarise(_out(core, al), idx, units, None, ("1.3",), "1.6.7", 3)
    assert m["n_open"] == 0
    assert m["story"]["first_open"] is None
    assert m["story"]["ties_alarm_days"] == 2


def test_summarise_carried_ticket_is_story_alarm_not_opening(core):
    idx = pd.date_range("2021-09-01", periods=6)
    units = ["1.3.1", "1.6.7"]
    al = pd.DataFrame(False, index=idx, columns=units)
    al["1.6.7"] = True  # alarm open on every monitored day
    carried = pd.DataFrame({"unit": ["1.6.7"], "open": [pd.Timestamp("2021-08-20")], "close": [idx[-1]]})
    out = core.Out("m", "adaptive", 0.5, al, carried)
    m = core.summarise(out, idx, units, None, ("1.3",), "1.6.7", 3)
    assert m["n_open"] == 0
    assert m["n_carry"] == 1
    assert m["story"]["first_open"] == "2021-08-20"
    assert m["story"]["carried_in"] is True
    assert m["story"]["alarm_days"] == 6
    assert m["n_modules_alarm_days"] == 1
