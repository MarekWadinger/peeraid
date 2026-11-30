"""``round5_dev`` with the cuts of a fixed budget; the config lives in ``round5_dev_b22.toml``. Post hoc."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("experiments.round5_dev", Path(__file__).with_name("round5_dev.py"))
assert _spec is not None and _spec.loader is not None  # the sibling module ships with this file
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
Config, Result, run = _m.Config, _m.Result, _m.run
