# type: ignore
# ruff: noqa: E501
"""Withheld Hill of Towie 2025: the duration rule alone, with its minor and major rules counted apart.

The 2025 year was scored once (``withheld_hot2025``). The duration rule (``rule_xy``) was then scored with one flag for
minor | major; ``peer.rule_xy_tickets`` counts the two rules as separate event sets, as the published method defines them.
This run re-scores only that competitor at its published setting on the same fold. Nothing of our method is run, tuned or
re-scored; the stored ``withheld_hot2025`` run stays the record of the pre-registered verdicts.
"""

import importlib.util
import time
from pathlib import Path

from anomalydetection.experiment import ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_w = _load("withheld_hot2025")
_tw = _w._tw
_sb = _w._sb
Row = _w.Row


class Config(_w.Config):
    competitors: list[str] = ["rule_xy"]


class Result(ExperimentResult):
    scored_year: int
    unit_years: float
    n_episodes: int
    competitors: list[Row]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    _tw.BASELINE = "optA"
    sc = _sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=_w.build_fold(c, config))
    methods = {m.name: m for m in c.methods()}
    rows = []
    for name in config.competitors:
        met, tk, es = _sb._metrics(c, sc, b, methods[name].nominal(b, c.PRIMARY_EPS), None)
        rows.append(Row(method=name, mode="published", eps=None, knob=None, params={}, metrics=met, ok=None, tickets=tk, episodes=es))  # fmt: skip
    return Result(scored_year=config.scored_year, unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
                  competitors=rows, seconds=time.time() - t0)  # fmt: skip
