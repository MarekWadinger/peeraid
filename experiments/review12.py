# type: ignore
# ruff: noqa: E501, B023, E731
"""H4 of ``review12_prestatement.md``: per farm, ours 1 d against ours 3 d, each cut bisected so its TOTAL openings (true or false, exempt or not)
reach round(budget x turbine-years) for budgets 1.0 and 2.0 per turbine-year. Harness as ``review11`` (H3; A1 folds, strict credit). Bracket (0.06, 1.5),
widened to (0.06, 3.0) only when that match fails (as F3); the bracket used is stored. Exempt false alarms at the cut are in the row metrics."""

import importlib.util
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r11 = _sib("review11")
rc, w3, tc = r11.rc, r11.w3, r11.tc
Row = rc.Row


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    budgets: list[float] = [1.0, 2.0]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    dur_days: list[int]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def match_open(c, b, make_out, target, bracket):
    outs, counts = {}, {}

    def count(x):
        if x not in outs:
            outs[x] = make_out(x)
            counts[x] = r11.n_open(c, b, outs[x])
        return counts[x]

    x, n = tc.match_count(count, target, bracket)
    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
    return x, n, ok, outs[x]


def one(c, sc, name, budgets):
    fold = w3.hot_fold(c, 24, {}) if name == "hot" else w3.cubico_fold(c, name, 24)
    b = c.Bench(name, fold=fold)
    sim = rc.Sim(b)
    ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
    rows = []
    uy = float(b.ctx.unit_years)
    for bud in budgets:
        tgt = int(round(bud * uy))
        for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
            hi = rc.BRACKET[1]
            x, n, ok, out = match_open(c, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET)
            if not ok:
                hi = rc.BRACKET_EXT[1]
                x, n, ok, out = match_open(c, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET_EXT)
            rc.add(rows, c, sc, b, nm, f"open:{bud}", out, knob=float(x), ok=ok, under=False,
                   params={"cut": float(x), "target_open": float(tgt), "realised_open": float(n), "bracket_hi": hi})  # fmt: skip
    sc_ep = b.ctx.scored
    dur = [int((e - o).days) + 1 for o, e in sc_ep[["onset", "end"]].itertuples(index=False)]
    return Fleet(fleet=name, n_units=len(b.ctx.units), unit_years=uy, n_episodes=len(sc_ep), months=list(b.ctx.months),
                 units=list(b.ctx.units), dur_days=dur, rows=rows)  # fmt: skip


def run(config: Config) -> Result:
    t0 = time.time()
    sc = r11._sb._core()
    c = sc.bench_core()
    return Result(fleets=[one(c, sc, f, config.budgets) for f in config.fleets], seconds=time.time() - t0)
