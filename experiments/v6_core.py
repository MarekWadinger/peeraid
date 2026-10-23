"""Shared v6 helper: the author's 2021 method (tag ``method-2021``) as a reference row.

Not an experiment (no TOML). ``baselines.v2021`` loads ``core/model.py`` from the tag: one pooled KNN over all units'
(Values, Yields) days, per-unit contamination from the pooled scores, one local KNN per unit (c0 = 0.0046, seed 42, the
2021 settings of ``case_main``). Here it is fitted on the history rows only and applied forward. The 2021 evaluation
split days at random and so saw the future; this forward use is not the 2021 protocol. Missing days are 0 for the fit
(as ``case_core.estimator_alarms``) and carry no alarm.
"""

import importlib.util
from pathlib import Path

import pandas as pd

C0_2021 = 0.0046
CLASSIFIER_2021 = "K Nearest Neighbors"


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def v2021_alarms(values: pd.DataFrame, n_hist: int, units: list[str]) -> pd.DataFrame:
    """Alarm days (rows after ``n_hist``) of the 2021 method; ``values`` = day x unit daily energy."""
    case = _sibling("case_core")
    yframe = case.with_yields(values)
    a = case.estimator_alarms("v2021", yframe, n_hist, units, CLASSIFIER_2021, C0_2021, 3.0)
    return a & values.iloc[n_hist:][units].notna()
