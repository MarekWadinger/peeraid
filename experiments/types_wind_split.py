# type: ignore
"""Variant D of `experiments/split_baselines_prestatement.md`: `types_wind` with the outage type on the rolling
baseline and the persistent type on the frozen one."""

import importlib.util
from pathlib import Path

_p = Path(__file__).with_name("types_wind.py")
_s = importlib.util.spec_from_file_location("experiments.types_wind", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
_orig = _m._unit_alarm_episodes


def _split(*a, **k):
    k.pop("baseline", None)
    return _orig(*a, outage_baseline="rolling", persistent_baseline="frozen", **k)


_m._unit_alarm_episodes = _split

Result = _m.Result
run = _m.run


class Config(_m.Config):
    baseline: str = "split"
