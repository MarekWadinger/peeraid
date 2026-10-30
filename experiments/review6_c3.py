# type: ignore
# ruff: noqa: E501
"""C3 of ``review6_prestatement.md``: withheld Hill of Towie 2025, our outage cut re-matched to the duration rule inside each bootstrap draw.

Post hoc and descriptive. Same fold and harness as ``withheld_hot2025`` / ``decoupling_e4`` (history 2024, scored 2025; option A outage
alarm via ``review_core.Sim``, exact for the rolling outage type). This experiment only stores, for a grid of outage cuts, the exempt
false openings (unit, month) and the detection of every scored fault, plus the duration rule's at its published setting; the
re-matching inside the draws is in ``review6_summarise.py``. No P1-P4 verdict is changed.
"""

import time

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _load(name: str):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


wh = _load("withheld_hot2025")
rc = _load("review_core")
GRID = sorted({*(float(v) for v in np.geomspace(0.06, 1.5, 200)), 0.5})


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    scored_root: str = "heldout_hot_2025"


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Result(ExperimentResult):
    n_units: int
    months: list[str]
    onset: list[str]
    unit_of_episode: list[int]
    month_of_episode: list[int]
    rule_det: list[bool]
    rule_false_u: list[int]
    rule_false_m: list[int]
    grid: list[float]
    ours_det: list[list[bool]]
    ours_false_u: list[list[int]]
    ours_false_m: list[list[int]]
    point_cut: float
    point_realised: int
    point_target: int
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = rc._sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=wh.build_fold(c, wh.Config(history_year=config.history_year, scored_year=config.scored_year, history_root=config.history_root, scored_root=config.scored_root)))  # fmt: skip
    sim = rc.Sim(b)

    def ours(thr):
        return rc.out_of(c, b, sim.episodes(thr, 1))

    def tab(out):
        _, _, es = rc._sb._metrics(c, sc, b, out, None)
        fl = sc.ticket_flags(c, b, out[1])
        fl = fl[fl["false_ex"]]
        return es, fl

    methods = {m.name: m for m in c.methods()}
    es_r, fl_r = tab(methods["rule_xy"].nominal(b, c.PRIMARY_EPS))
    det, fu, fm = [], [], []
    for d in GRID:
        es, fl = tab(ours(d))
        det.append([bool(v) for v in es["det"]])
        fu.append([int(v) for v in fl["u"]])
        fm.append([int(v) for v in fl["m"]])
    x, n, _ok, _ = rc.match(c, sc, b, ours, len(fl_r), rc.BRACKET)
    ons = b.ctx.scored["onset"].astype(str).str[:10].tolist()
    return Result(n_units=len(b.ctx.units), months=list(b.ctx.months), onset=ons,
                  unit_of_episode=[int(v) for v in es_r["u"]], month_of_episode=[int(v) for v in es_r["m"]],
                  rule_det=[bool(v) for v in es_r["det"]], rule_false_u=[int(v) for v in fl_r["u"]],
                  rule_false_m=[int(v) for v in fl_r["m"]], grid=GRID, ours_det=det, ours_false_u=fu, ours_false_m=fm,
                  point_cut=float(x), point_realised=int(n), point_target=len(fl_r), seconds=time.time() - t0)  # fmt: skip
