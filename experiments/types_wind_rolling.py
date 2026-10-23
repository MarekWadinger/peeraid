# type: ignore
"""Variant C of `experiments/baseline_fix_prestatement.md`: `types_wind` with the rolling (no-freeze) baseline."""

import importlib.util
from pathlib import Path

_p = Path(__file__).with_name("types_wind.py")
_s = importlib.util.spec_from_file_location("experiments.types_wind", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)

Result = _m.Result
run = _m.run


class Config(_m.Config):
    baseline: str = "rolling"
