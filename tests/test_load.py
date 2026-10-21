import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from anomalydetection.core.load import get_se_as_df

RECORD = {
    "created_on": "2021-06-17 21:58:58+00:00",
    "created_on_local": "2021-06-17 23:58:58",
    "Inverter 1": {"color": "#30F291", "energy_kWh": 660.3},
    "Module 1.1.1": {"color": "#3091F2", "energy_kWh": 4.6},
}


def write(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "se.json"
    path.write_text(json.dumps(records))
    return path


def test_valid_records_load(tmp_path: Path) -> None:
    df = get_se_as_df(write(tmp_path, [RECORD]))
    assert df.loc[:, "Module 1.1.1"].iloc[0] == 4.6


@pytest.mark.parametrize(
    "bad",
    [
        {**RECORD, "Module 1.1.1": {"color": "#3091F2", "energy_kWh": -1.0}},  # negative energy
        {**RECORD, "Module 1.1.1": {"color": "#3091F2"}},  # missing energy
        {**RECORD, "Module 1.1.1": 4.6},  # entity not a reading
        {k: v for k, v in RECORD.items() if k != "created_on"},  # no timestamp
    ],
)
def test_malformed_records_rejected(tmp_path: Path, bad: dict) -> None:
    with pytest.raises(ValidationError):
        get_se_as_df(write(tmp_path, [bad]))


def test_train_test_split_seed_zero_is_deterministic():
    from anomalydetection.anomaly_detection import json_to_df
    from anomalydetection.core.preprocess import train_test_split

    df = json_to_df("data/se_daily.json")
    assert train_test_split(df, random_state_num=0)[0].index.equals(train_test_split(df, random_state_num=0)[0].index)


def test_robust_standardise_removes_unit_gain_and_offset():
    import numpy as np
    import pandas as pd

    from anomalydetection.core.preprocess import robust_standardise

    s = np.sin(np.arange(200) / 5)
    cols = pd.MultiIndex.from_tuples([("x", "a"), ("x", "b"), ("x", "c")])
    df = pd.DataFrame(np.c_[s, 3 * s + 7, np.ones(200)], columns=cols)
    train, test = robust_standardise(df.iloc[:100], df.iloc[100:])
    assert np.allclose(train[("x", "a")], train[("x", "b")]) and np.allclose(test[("x", "a")], test[("x", "b")])
    assert (train[("x", "c")] == 0).all()
