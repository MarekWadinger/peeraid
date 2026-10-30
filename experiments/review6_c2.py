# type: ignore
# ruff: noqa: E501
"""C2 of ``review6_prestatement.md``: our outage alarm with a 1-day and a 3-day trigger swept over the outage cut on the PV fleet.

Fault-free PVDAQ 9069 (history 365 d, follow-up 365 d, eligible strings) gives false openings per string-year at each cut; the
manuscript's injected steps (5-30 %, 2 per depth) and outages (1-2 d, 4 per length) from ``simple_inject._inject`` give recall,
20 seeds, credit = a NEW opening in [onset, end + 2 d] (``simple_inject._score``). Same ``review_core.Sim`` as the wind sweep
(``trigger_budget``); grid as there. The reading at the budgets is done in ``review6_summarise.py``. EXPLORATORY, descriptive.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _load("review_core")
si = _load("simple_inject")
HIST = si.HIST
GRID = sorted({*(float(v) for v in np.geomspace(0.06, 3.0, 60)), 0.5, 1.0})
ON_DELAYS = (1, 3)


class Config(ExperimentConfig):
    fleets: list[str] = ["9069"]
    per_step: int = 2
    per_outage: int = 4


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Clean(_S):
    fleet: str
    on_delay: int
    d_big: float
    n_open: int
    string_years: float


class Recall(_S):
    fleet: str
    seed: int
    on_delay: int
    d_big: float
    kind: str
    n: int
    n_new: int


class Result(ExperimentResult):
    clean: list[Clean]
    recall: list[Recall]
    grid: list[float]


def _sim(Y):
    return rc.Sim(SimpleNamespace(ctx=SimpleNamespace(hist=Y.iloc[:HIST], mon=Y.iloc[HIST:])))


def _eps(sim, d, k, ok):
    ep = sim.episodes(d, k)
    ep = ep[ep["unit"].isin(ok)] if len(ep) else ep
    return ep.assign(rule="outage")


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step, per_ramp=1, per_outage=config.per_outage)
    clean, recall = [], []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        uy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
        sx = _sim(X)
        for k in ON_DELAYS:
            for d in GRID:
                e = _eps(sx, d, k, ok)
                n = int((e["open"] >= X.index[HIST]).sum()) if len(e) else 0
                clean.append(Clean(fleet=fleet, on_delay=k, d_big=d, n_open=n, string_years=uy))
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(
                    X, kind, rng, ok, icfg
                )  # the generator stream of the manuscript (ramps drawn to keep it)
                if kind == "ramp":
                    continue
                valid = Y["Values"].notna()
                sy = _sim(Y)
                for k in ON_DELAYS:
                    for d in GRID:
                        e = _eps(sy, d, k, ok)
                        hits = [si._score(e, Y.index, f, valid[f[0]].to_numpy(), 1.0)["new_opening"] for f in fl]
                        recall.append(
                            Recall(
                                fleet=fleet,
                                seed=seed,
                                on_delay=k,
                                d_big=d,
                                kind=kind,
                                n=len(hits),
                                n_new=int(sum(hits)),
                            )
                        )
    return Result(clean=clean, recall=recall, grid=GRID)
