# type: ignore
# ruff: noqa: E501, B023
"""R1 of ``review26_prestatement.md``: symmetric matching. Each method moves only its own single scale parameter to a per-farm
budget (exempt false alarms per turbine-year, or label-free total openings per turbine-year). EXPLORATORY (seen farms)."""

import time

from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import rule_xy  # noqa: F401  (documented: rule_xy(threshold=x) is the duration-rule knob)


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
tc, _sb, _w6, Row = rc.tc, rc._sb, rc._w6, rc.Row
BR = {"ours_1d": (0.06, 1.5), "ours_3d": (0.06, 1.5), "rule_xy": (0.03, 1.0), "leloux_pub": (0.3, 8.0)}


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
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
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        uy = float(b.ctx.unit_years)
        methods = {m.name: m for m in c.methods()}
        make = {
            "ours_1d": lambda x: rc.out_of(c, b, sim.episodes(x, 1)),
            "ours_3d": lambda x: rc.out_of(c, b, sim.episodes(x, 3)),
            "rule_xy": lambda x: methods["rule_xy"].knob(b, c.PRIMARY_EPS, x),
            "leloux_pub": lambda x: methods["leloux_pub"].knob(b, c.PRIMARY_EPS, x),
        }
        rows: list = []
        # published points (reference)
        for nm in ("rule_xy", "leloux_pub"):
            rc.add(rows, c, sc, b, nm, "published", methods[nm].nominal(b, c.PRIMARY_EPS), under=False)
        rc.add(rows, c, sc, b, "ours_1d", "published", make["ours_1d"](0.5), knob=0.5, under=False)
        rc.add(rows, c, sc, b, "ours_3d", "published", make["ours_3d"](0.5), knob=0.5, under=False)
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
        fleets.append(Fleet(fleet=name, n_units=len(b.ctx.units), unit_years=uy, n_episodes=len(b.ctx.scored),
                            months=list(b.ctx.months), units=list(b.ctx.units), cell_years=sc.cell_years(b), rows=rows))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
