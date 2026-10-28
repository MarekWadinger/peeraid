# ruff: noqa: E501
"""Trigger-by-budget curves (``trigger_budget_prestatement.md``): the option A outage alarm with a 1-day and a 3-day trigger
swept over d_big on the three wind fleets (same folds, harness, grid as ``review_wind`` analysis I/B). EXPLORATORY."""

import time

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
_sb, _w6, Row = rc._sb, rc._w6, rc.Row
CURVE_GRID = sorted({*(float(v) for v in np.geomspace(0.06, 3.0, 60)), 0.5, 1.0})  # as review_wind
ON_DELAYS = (1, 3)


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    curve_grid: list[float]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        rows: list = []
        for k in ON_DELAYS:
            for d in CURVE_GRID:
                rc.add(rows, c, sc, b, f"ours_{k}d", "curve", rc.out_of(c, b, sim.episodes(d, k)), knob=float(d),
                       params={"d_big": float(d), "on_delay": float(k)}, under=False)  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(b.ctx.units), unit_years=float(b.ctx.unit_years),
                            n_episodes=len(b.ctx.scored), months=list(b.ctx.months), units=list(b.ctx.units), rows=rows))  # fmt: skip
    return Result(fleets=fleets, curve_grid=CURVE_GRID, seconds=time.time() - t0)
