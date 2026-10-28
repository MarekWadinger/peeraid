"""Analysis F on PVDAQ 7333 (code of `review_pv_core.py`, one fleet per run)."""

import importlib.util
from pathlib import Path

_p = Path(__file__).with_name("review_pv_core.py")
_s = importlib.util.spec_from_file_location("experiments.review_pv_core", _p)
assert _s is not None and _s.loader is not None
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
Result = _m.Result
run = _m.run
Config = _m.Config
