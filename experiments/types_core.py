"""Shared helpers of the ``types_*`` runs (decoupled alarm types, ``research/ALARM_TYPES.md``). Not an experiment.

Reuses the v6 / simple harness unchanged; only converts the type episodes of ``anomalydetection.alarm_types`` into the
alarm frames and episode tables those harnesses score.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

GRACE = 2
"""Days after the end of a labelled episode in which an opening still counts (``jam_core.GRACE``)."""


def sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def alarm_frame(ep: pd.DataFrame, index: pd.DatetimeIndex, columns: list[str]) -> pd.DataFrame:
    """Day x unit bool frame, True from ``open`` up to (not including) ``close`` (NaT: to the end)."""
    out = pd.DataFrame(False, index=index, columns=columns)
    for u, o, c in zip(ep["unit"], ep["open"], ep["close"], strict=True):
        if u in out.columns and o <= index[-1]:
            out.loc[o : (index[-1] if pd.isna(c) else c - pd.Timedelta(days=1)), u] = True
    return out


def caught(ep: pd.DataFrame, unit: str, onset: pd.Timestamp, end: pd.Timestamp) -> float | None:
    """Days from ``onset`` to the first opening of ``unit`` in [onset, end + GRACE]; None if there is none."""
    o = ep.loc[ep["unit"] == unit, "open"]
    hit = o[(o >= onset) & (o <= end + pd.Timedelta(days=GRACE))]
    return float((hit.min() - onset).days) if len(hit) else None


def runs_of(flag: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first day, last day) of the maximal True runs of a daily bool series."""
    f = flag.to_numpy(dtype=int)
    d = np.diff(np.concatenate([[0], f, [0]]))
    return [
        (flag.index[i], flag.index[j - 1]) for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)
    ]


def match_count(count_of, target: int, bracket: tuple[float, float], iters: int = 24) -> tuple[float, int]:
    """Knob (log bisection over ``bracket``; count falls as the knob grows) whose count is closest to ``target``.

    As ``v6_wind.match_false`` except ties: of the knobs with the same (closest, then smaller) count, the smallest
    is returned (the most sensitive one). With a target of 0 this keeps the most sensitive silent setting, not the edge
    of the bracket. The caller's closure may cache ``count_of``.
    """
    lo, hi = np.log(bracket[0]), np.log(bracket[1])
    cache: dict[float, int] = {}

    def f(y: float) -> int:
        x = float(np.exp(y))
        if x not in cache:
            cache[x] = int(count_of(x))
        return cache[x]

    f(lo)
    f(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    x, n = min(cache.items(), key=lambda kv: (abs(kv[1] - target), kv[1], kv[0]))
    return x, n
