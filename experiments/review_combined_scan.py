# type: ignore
# ruff: noqa: E501, B023
"""Robustness check of analysis C, ADDED after the first review_wind run showed that the combined rule with d_small fixed at
0.05 did not reach either competitor's false-alarm count by bisection (not in the pre-statement; see the note).

Scans the combined (v6) rule over a fixed grid of the outage cut d_big (d_small 0.05, n 7, window 90, frozen baseline,
``simple_rule``) on the three wind fleets: exempt false-alarm count, recall, and the share of faults starting under an
already-open combined alarm. Shows whether the count is monotone in d_big and what the lowest reachable count is.
EXPLORATORY: every fleet was seen before.
"""

import time

import numpy as np

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
_sb, _w6, Row = rc._sb, rc._w6, rc.Row
GRID = sorted({*(float(v) for v in np.geomspace(0.06, 3.0, 30)), 0.5, 1.0})


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


_S = _sb._S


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
    grid: list[float]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    g = c._jreal.GROUPS
    out = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        rows = []
        for d in GRID:
            o = c._alarm_out(c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_big=d)))
            rc.add(
                rows, c, sc, b, "combined_outcut", "scan", o, knob=float(d), params={"d_big": float(d), "d_small": 0.05}
            )
        out.append(Fleet(fleet=name, n_units=len(b.ctx.units), unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
                         months=list(b.ctx.months), units=list(b.ctx.units), rows=rows))  # fmt: skip
    return Result(fleets=out, grid=GRID, seconds=time.time() - t0)
