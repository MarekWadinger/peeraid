"""R2 (``review26_r2``) at a fixed budget; the config lives in ``review26_r2_b22.toml``. Post hoc."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("experiments.review26_r2", Path(__file__).with_name("review26_r2.py"))
assert _spec is not None and _spec.loader is not None  # the sibling module ships with this file
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
Config, Result, run = _m.Config, _m.Result, _m.run
