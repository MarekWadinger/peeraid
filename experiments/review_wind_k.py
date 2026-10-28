# type: ignore
# ruff: noqa: E501, B023
"""Analysis K (``review_analyses_prestatement.md``): papatheou_evs, cambron_ewma and skomedal_pub at published settings on
the three wind fleets (``bench_core.methods()``), and the option A outage alarm matched to each one's exempt false count.
Same folds, harness and matching as ``review_wind``. EXPLORATORY: every fleet was seen before.
"""

import time

from pydantic import BaseModel, ConfigDict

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
EXTRA = ("papatheou_evs", "cambron_ewma", "skomedal_pub")


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    methods: list[str] = list(EXTRA)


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
    seconds: dict[str, float]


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
        rows, secs = [], {}
        methods = {m.name: m for m in c.methods()}
        for nm in config.methods:
            t1 = time.time()
            out = methods[nm].nominal(b, c.PRIMARY_EPS)
            met = rc.add(rows, c, sc, b, nm, "published", out, under=False)
            secs[nm] = time.time() - t1
            target = int(met["n_false_exempt"])
            x, n, ok, o = rc.match(c, sc, b, lambda x: rc.out_of(c, b, sim.episodes(x)), target, rc.BRACKET)
            rc.add(rows, c, sc, b, "ours_1d", f"matched:{nm}", o, knob=float(x), ok=ok, under=False,
                   params={"cut": float(x), "target_false_exempt": float(target), "realised_false_exempt": float(n)})  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(b.ctx.units), unit_years=float(b.ctx.unit_years),
                            n_episodes=len(b.ctx.scored), months=list(b.ctx.months), units=list(b.ctx.units),
                            cell_years=sc.cell_years(b), rows=rows, seconds=secs))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
