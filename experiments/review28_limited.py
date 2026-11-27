"""Post hoc variant of ``review28`` (not in the plan): Hill of Towie native inputs without power-limited periods.
The configuration ``review28_limited.toml`` sets ``drop_power_limited``; the code is ``review28``'s."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("experiments.review28", Path(__file__).with_name("review28.py"))
assert _spec is not None and _spec.loader is not None
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
Config, Result, run = _m.Config, _m.Result, _m.run
