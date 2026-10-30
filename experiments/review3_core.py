# type: ignore
# ruff: noqa: E501
"""Shared helpers of ``review3_prestatement.md`` (A1-A5). Not an experiment (no TOML). Reuses the library and the review helpers."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def standing(ep: pd.DataFrame, index: pd.DatetimeIndex, units: list[str]) -> dict[str, float]:
    """A4 indicators of one alarm type: open duration (days; alarms still open at the end are censored at the last day, so the
    duration is a lower bound), share open longer than 7 / 30 days, and the number of alarms open at once per site and day."""
    ep = ep[ep["unit"].isin(units)]
    end = index[-1] + pd.Timedelta(days=1)
    dur = np.array(
        [((end if pd.isna(c) else c) - o).days for o, c in zip(ep["open"], ep["close"], strict=True)], dtype=float
    )
    frame = pd.DataFrame(False, index=index, columns=list(units))
    for u, o, c in zip(ep["unit"], ep["open"], ep["close"], strict=True):
        frame.loc[o : (index[-1] if pd.isna(c) else c - pd.Timedelta(days=1)), u] = True
    conc = frame.sum(axis=1)
    n = len(dur)
    return {
        "n_alarms": float(n),
        "n_open_at_end": float(ep["close"].isna().sum()),
        "dur_median": float(np.median(dur)) if n else float("nan"),
        "dur_p90": float(np.percentile(dur, 90)) if n else float("nan"),
        "share_gt7": float((dur > 7).mean()) if n else float("nan"),
        "share_gt30": float((dur > 30).mean()) if n else float("nan"),
        "open_at_once_mean": float(conc.mean()),
        "open_at_once_peak": float(conc.max()),
        "n_units": float(len(units)),
        "n_days": float(len(index)),
    }
