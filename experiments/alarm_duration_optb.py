# type: ignore
"""`alarm_duration` for option A (split baselines) and option B (`option_b_prestatement.md`)."""

import importlib.util
from pathlib import Path

_d = Path(__file__).parent


def _load(name):
    s = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_m = _load("alarm_duration")
_core = _load("option_b_core")
_orig = _m.unit_alarm_episodes
Result = _m.Result


class Config(_m.Config):
    variants: dict[str, str] = {"A": "optA", "B": "optB"}
    clip_quantile: float | None = None
    off_delay: int = 1


def run(config: Config):
    _m.unit_alarm_episodes = _core.patched(_orig, config.clip_quantile, config.off_delay)
    return _m.run(config)
