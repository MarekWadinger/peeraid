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
