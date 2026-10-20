"""Public API rejects invalid arguments before running (pydantic validate_call)."""

import pandas as pd
import pytest
from pydantic import ValidationError

from anomalydetection.anomaly_detection import json_to_df, scale_df
from anomalydetection.core.load import get_se_as_df
from anomalydetection.core.model import load_model, train_model
from anomalydetection.core.preprocess import train_test_split

DF = pd.DataFrame({"a": [1.0, 2.0]})


@pytest.mark.parametrize(
    "call",
    [
        lambda: train_test_split(DF, train_size=1.5),  # split must be in (0, 1)
        # deliberately wrong types below: ty flags them statically, pydantic must still reject them at runtime
        lambda: scale_df(DF, scale="minmx"),  # ty: ignore[invalid-argument-type]
        lambda: json_to_df(DF, max_na_fraction=2),  # fraction > 1
        lambda: json_to_df(DF, level_set=0),  # nesting level starts at 1
        lambda: train_model(DF, outliers_rate=-0.1),  # contamination must be > 0
        lambda: train_model([1, 2, 3]),  # ty: ignore[invalid-argument-type]
        lambda: get_se_as_df("does/not/exist.json"),  # missing input file
        lambda: load_model("missing.joblib"),  # missing model file
    ],
)
def test_invalid_arguments_raise_validation_error(call) -> None:
    with pytest.raises(ValidationError):
        call()
