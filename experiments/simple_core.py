# type: ignore
"""Shared code of the simple-rule study (``simple_*`` runs). EXPLORATORY; pre-statement ``simple_prestatement.md``.

Not an experiment (no TOML). Reuses ``bench_core`` (fleets, harness, comparators) unchanged.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anomalydetection.simple_rule import simple_rule

DEFAULTS = {"window": 90, "d_big": 0.5, "d_small": 0.05, "n": 7}
"""Fixed before any run (simple_prestatement.md); never tuned."""
OFFSET_CUT, OFFSET_SHARE = 0.05, 0.10
"""Offset fleet (prestatement H1): share of units with |history median peer residual| >= cut is >= share."""
CORE_FLEETS = ("hot_ho", "hot_design", "penmanshiel", "kelmarsh", "2107", "7333", "9068")
SENS_W, SENS_D, SENS_N = (30, 90, 180), (0.03, 0.05, 0.1), (3, 7)


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bench_core():
    return _sibling("bench_core")


def simple_alarms(hist: pd.DataFrame, mon: pd.DataFrame, groups: str, **params: Any) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    return simple_rule(hist, mon, groups=groups, **p)


def offset_stat(hist: pd.DataFrame, groups: str, units: list[str]) -> dict[str, float]:
    """Label-free descriptor of static offsets in the history: share of units with |median gated residual| >= cut."""
    from anomalydetection.peer import peer_residuals

    r = peer_residuals(hist, "Values", groups, True)[units]
    m = r.median().abs().dropna()
    return {"share_offset": float((m >= OFFSET_CUT).mean()), "median_abs_offset": float(m.median()),
            "p90_abs_offset": float(m.quantile(0.9)), "n_units": int(len(m))}  # fmt: skip


def ticket_flags(c: Any, b: Any, tickets: pd.DataFrame) -> pd.DataFrame:
    """Per monitored opening: unit index, month index, false (raw), false (exempt); the definitions of
    ``jam_core.score_tickets``."""
    jam = c._jam
    fold, ctx = b.fold, b.ctx
    tk = tickets[tickets["unit"].isin(ctx.units)]
    tk = tk[(tk["open"] >= fold.hist_end) & (tk["open"] <= fold.X.index[-1])].reset_index(drop=True)
    g = pd.Timedelta(days=jam.GRACE)
    false = np.ones(len(tk), dtype=bool)
    in_exempt = np.zeros(len(tk), dtype=bool)
    ex = fold.exempt
    for u, grp in tk.groupby("unit"):
        idx = grp.index.to_numpy()
        mine = ctx.ey[ctx.ey["unit"] == u]
        if len(mine):
            false[idx] = ~jam._within(grp["open"].to_numpy(), mine["onset"].to_numpy(), (mine["end"] + g).to_numpy())
        if ex is not None and u in ex.columns:
            cs = ex[u].to_numpy().cumsum()
            pos_o = ex.index.get_indexer(grp["open"], method="bfill")
            pos_c = ex.index.get_indexer(grp["close"], method="ffill")
            before = np.where(pos_o > 0, cs[np.maximum(pos_o - 1, 0)], 0)
            ok = (pos_o >= 0) & (pos_c >= 0)
            in_exempt[idx] = ok & (cs[np.maximum(pos_c, 0)] - before > 0)
    uidx = {u: i for i, u in enumerate(ctx.units)}
    months = {m: i for i, m in enumerate(ctx.months)}
    mon = pd.PeriodIndex(tk["open"], freq="M").astype(str)
    return pd.DataFrame({"u": tk["unit"].map(uidx).to_numpy(), "m": [months[m] for m in mon], "false": false,
                         "false_ex": false & ~in_exempt})  # fmt: skip


def episode_table(b: Any, ttd: list[int]) -> pd.DataFrame:
    """Scored episodes: unit index, onset month index, detected, delay, duration (days)."""
    ctx = b.ctx
    sc = ctx.scored
    uidx = {u: i for i, u in enumerate(ctx.units)}
    months = {m: i for i, m in enumerate(ctx.months)}
    mon = pd.PeriodIndex(sc["onset"], freq="M").astype(str)
    dur = (sc["end"] - sc["onset"]).dt.days.to_numpy() + 1
    return pd.DataFrame({"u": sc["unit"].map(uidx).to_numpy(), "m": [months[m] for m in mon],
                         "det": np.asarray(ttd) >= 0, "ttd": np.asarray(ttd), "dur": dur})  # fmt: skip


def cell_years(b: Any) -> list[list[float]]:
    """Unit-years per (unit, month) cell, units x months."""
    ctx = b.ctx
    key = ctx.obs.index.to_period("M").astype(str)
    out = ctx.obs.astype(float).groupby(key).sum().reindex(ctx.months).T.reindex(ctx.units) / 365.25
    return out.to_numpy().tolist()
