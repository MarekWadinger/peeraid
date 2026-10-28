# type: ignore
"""Operating curve of the outage alarm on the three wind fleets (``journal_extras_prestatement.md``, part 1).

Sweeps the outage cut ``d_big`` over a fixed grid with the frozen option A alarm (outage type on the rolling 90-day
baseline), scored by the harness of ``types_wind`` / ``split_baselines`` (same folds, same exempt false-alarm
convention,
same episode recall). EXPLORATORY and post hoc: every fleet was seen before; nothing is tuned.
"""

import time

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")

GRID = [float(v) for v in np.geomspace(0.06, 1.5, 25)] + [0.5]
"""25 log-spaced cuts from 0.06 to 1.5 plus the published 0.5."""


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Point(_S):
    d_big: float
    metrics: dict[str, float]
    ttd: list[float]


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    points: list[Point]


class Result(ExperimentResult):
    grid: list[float]
    fleets: list[Fleet]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units = b.ctx.units
        points: list[Point] = []
        for d in GRID:
            ep = unit_alarm_episodes(
                b.ctx.hist, b.ctx.mon, d_big=d, groups="string",
                outage_baseline="rolling", persistent_baseline="frozen",
            )  # fmt: skip
            ep = ep[ep["unit"].isin(units) & (ep["type"] == "outage")]
            frame = tc.alarm_frame(ep, b.ctx.mon.index, units)
            met, _, es = _sb._metrics(c, sc, b, c._alarm_out(c._units(b, frame)), None)
            points.append(Point(d_big=d, metrics=met, ttd=[float(v) for v in es["ttd"]]))
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years),
                            n_episodes=len(b.ctx.scored), points=points))  # fmt: skip
    return Result(grid=GRID, fleets=fleets, seconds=time.time() - t0)
