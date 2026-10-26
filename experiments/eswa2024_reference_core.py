# type: ignore
"""ESWA 2024 reference row (``eswa2024_reference_prestatement.md``): safeband / AID on a unit's own daily energy.

Not an experiment (no TOML). ``sb_alarms`` runs ``jam_engine.SbEngine`` (q = 0.99735, grace 20, protected update,
change-point re-basing t_a = round(t_e / 4)) per unit on the day x unit energy matrix: history rows learn, monitored
rows are scored, forward only. Alarm day = the scorer's flag (n = 1); an alarm run is one alarm.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SB_WINDOW = 30
VARIANTS = ("safeband", "safeband_deficit")


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_en = _sibling("jam_engine")
MAD_TO_SIGMA = 1.4826


def sb_alarms(
    values: pd.DataFrame, n_hist: int, units: list[str], variant: str, window: int = SB_WINDOW
) -> pd.DataFrame:
    """Alarm days (rows after ``n_hist``, columns ``units``) of safeband on each unit's own daily energy.

    ``variant``: "safeband" = the library's two-sided flag, "safeband_deficit" = flags below the rolling mean only."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    x = values[units].to_numpy(dtype=float)
    hist = x[:n_hist]
    sig = np.array([MAD_TO_SIGMA * np.nanmedian(np.abs(c[np.isfinite(c)] - np.nanmedian(c))) if np.isfinite(c).any()
                    else np.nan for c in hist.T])  # fmt: skip
    pos = sig[np.isfinite(sig) & (sig > 0)]
    floor = 0.1 * float(np.median(pos)) if pos.size else 1e-12
    eng = _en.SbEngine(x.shape[1], window, floor)
    allow = np.ones(x.shape[1], dtype=bool)
    out = np.zeros(x.shape, dtype=bool)
    for t in range(len(x)):
        valid = np.isfinite(x[t])
        e = eng.predict(x[t], valid)
        f = eng.flag & valid
        out[t] = f if variant == "safeband" else f & (e < 0)
        eng.learn(x[t], valid, allow)
    a = pd.DataFrame(out[n_hist:], index=values.index[n_hist:], columns=units)
    return a & values.iloc[n_hist:][units].notna()
