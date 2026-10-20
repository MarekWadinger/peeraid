"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

import json
from datetime import datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, TypeAdapter, model_validator

from anomalydetection._validation import ExistingFile, validated


class EnergyReading(BaseModel):
    """Daily energy of one entity (inverter, string or module)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    color: str
    energy_kWh: NonNegativeFloat


class SolarEdgeRecord(BaseModel):
    """One day of SolarEdge telemetry: timestamps plus one reading per entity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    created_on: datetime
    created_on_local: str | None = None
    readings: dict[str, EnergyReading]

    @model_validator(mode="before")
    @classmethod
    def _split_readings(cls, raw: Any) -> Any:
        # raw JSON is flat: every key besides the timestamps is an entity ("Inverter 1", "Module 1.1.1", ...)
        if not isinstance(raw, dict):
            return raw
        meta = {"created_on", "created_on_local"}
        return {k: v for k, v in raw.items() if k in meta} | {
            "readings": {k: v for k, v in raw.items() if k not in meta}
        }


_RECORDS = TypeAdapter(list[SolarEdgeRecord])


@validated
def get_se_as_df(filename: ExistingFile):
    """

    :param filename:
    :return:
    """
    with open(filename, encoding="utf-8") as my_file:
        data = json.loads(my_file.read())
    # fail loudly on malformed input; the frame below is still built from the raw records
    _RECORDS.validate_python(data)
    for record in data:
        for key, value in record.items():
            if isinstance(value, dict):
                # extract only kWh
                kwh = value["energy_kWh"]
                record[key] = kwh
    df = pd.DataFrame(data)
    # convert string to datetime object
    df["created_on"] = pd.to_datetime(df["created_on"])
    df = df.set_index("created_on")
    return df


if __name__ == "__main__":
    FILENAME = "../se_daily.json"
    df_ = get_se_as_df(FILENAME)
    print(df_.head)
