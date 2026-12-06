# type: ignore
# ruff: noqa: E501, B023
"""POST HOC symmetric design on the withheld Hill of Towie 2025 year (``withheld_symmetric_prestatement.md``).

The code path of ``review26_r1`` (ours 1 d, ours 3 d, duration rule, per-test peer rule) plus the prediction rule as in
``review28`` (``papatheou_port``), unchanged; only the fleet is swapped to the fold of ``withheld_hot2025`` (history 2024,
scored 2025). Every method moves only its own single scale parameter to a per-year budget."""

import importlib.util
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from anomalydetection import competitors as cp
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = _load("review_core")
_wh = _load("withheld_hot2025")
tc, _sb = rc.tc, rc._sb
Row = rc.Row
BR = {"ours_1d": (0.06, 1.5), "ours_3d": (0.06, 1.5), "rule_xy": (0.03, 1.0), "leloux_pub": (0.3, 8.0),
      "papatheou_port": (0.3, 8.0)}  # fmt: skip


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    scored_root: str = "heldout_hot_2025"
    budgets_false: list[float] = [0.5, 1.0, 2.2, 3.3]
    budgets_open: list[float] = [1.0, 2.0, 4.0]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = rc._sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=_wh.build_fold(c, _wh.Config(history_year=config.history_year, scored_year=config.scored_year,
                                                         history_root=config.history_root, scored_root=config.scored_root)))  # fmt: skip
    sim = rc.Sim(b)
    uy = float(b.ctx.unit_years)
    methods = {m.name: m for m in c.methods()}
    make = {
        "ours_1d": lambda x: rc.out_of(c, b, sim.episodes(x, 1)),
        "ours_3d": lambda x: rc.out_of(c, b, sim.episodes(x, 3)),
        "rule_xy": lambda x: methods["rule_xy"].knob(b, c.PRIMARY_EPS, x),
        "leloux_pub": lambda x: methods["leloux_pub"].knob(b, c.PRIMARY_EPS, x),
        "papatheou_port": lambda x: c._alarm_out(
            c._units(b, cp.papatheou_evs(b.ctx.hist, b.ctx.mon, alpha=10.0 ** (-x), groups="fleet").astype(bool))
        ),
    }
    rows: list = []
    for nm in ("rule_xy", "leloux_pub"):
        rc.add(rows, c, sc, b, nm, "published", methods[nm].nominal(b, c.PRIMARY_EPS), under=False)
    rc.add(rows, c, sc, b, "ours_1d", "published", make["ours_1d"](0.5), knob=0.5, under=False)
    rc.add(rows, c, sc, b, "ours_3d", "published", make["ours_3d"](0.5), knob=0.5, under=False)
    rc.add(rows, c, sc, b, "papatheou_port", "published", make["papatheou_port"](2.0), knob=2.0, under=False)
    for kind, budgets in (("false", config.budgets_false), ("open", config.budgets_open)):
        for B in budgets:
            target = int(round(B * uy))
            for nm, mk in make.items():
                outs, counts = {}, {}

                def count(x, mk=mk, outs=outs, counts=counts, kind=kind):
                    if x not in outs:
                        outs[x] = mk(x)
                        counts[x] = rc.false_count(c, sc, b, outs[x]) if kind == "false" else int(len(outs[x][1]))
                    return counts[x]

                x, n = tc.match_count(count, target, BR[nm])
                ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
                rc.add(rows, c, sc, b, nm, f"{kind}{B}", outs[x], knob=float(x), ok=ok, under=False,
                       params={"knob": float(x), "target": float(target), "realised": float(n), "budget": float(B)})  # fmt: skip
    fleet = Fleet(fleet="hot2025", n_units=len(b.ctx.units), unit_years=uy, n_episodes=len(b.ctx.scored),
                  months=list(b.ctx.months), units=list(b.ctx.units), cell_years=sc.cell_years(b), rows=rows)  # fmt: skip
    return Result(fleets=[fleet], seconds=time.time() - t0)
