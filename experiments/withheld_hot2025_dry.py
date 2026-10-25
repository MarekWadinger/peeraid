# type: ignore
"""Plumbing check of ``withheld_hot2025`` on seen data: history 2023, scored 2024 (both in ``data/external``).

Not a result: it only shows the harness runs end to end and reproduces the option A numbers on a seen year.
"""

import importlib.util
from pathlib import Path

_d = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("experiments.withheld_hot2025", _d / "withheld_hot2025.py")
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)

Result = _m.Result


class Config(_m.Config):
    history_year: int = 2023
    scored_year: int = 2024
    scored_root: str = ""


run = _m.run
