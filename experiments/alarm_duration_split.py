# type: ignore
"""Variant D of `experiments/split_baselines_prestatement.md`: `alarm_duration` with A (frozen) and D (split)."""

import importlib.util
from pathlib import Path

_p = Path(__file__).with_name("alarm_duration.py")
_s = importlib.util.spec_from_file_location("experiments.alarm_duration", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
_orig = _m.unit_alarm_episodes


def _uae(*a, baseline="frozen", **k):
    if baseline == "split":
        return _orig(*a, outage_baseline="rolling", persistent_baseline="frozen", **k)
    return _orig(*a, baseline=baseline, **k)


_m.unit_alarm_episodes = _uae

Result = _m.Result
run = _m.run


class Config(_m.Config):
    variants: dict[str, str] = {"A": "frozen", "D": "split"}
