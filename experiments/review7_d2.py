# type: ignore
# ruff: noqa: E501
"""D2 of ``review7_prestatement.md``: deficit days of each Hill of Towie 2025 stop (the withheld year), for the sensitivity that takes P(k)
from the 2025 stops themselves. Same fold as ``review6_c3`` (history 2024, scored 2025). The development matched cut c3 (three-day variant,
Hill of Towie, as in round-5 M1) is read from the stored ``round5_dev`` run; n_def = valid days of [onset, end] with x_roll < -c3.
Everything else of D2 (leave-one-farm-out, 2024 stops) is computed from the stored ``round5_dev`` run in ``review7_summarise.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


wh = _load("withheld_hot2025")
rc = _load("review_core")
rs = _load("review_summarise")


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    scored_root: str = "heldout_hot_2025"


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Stop(_S):
    unit: str
    onset: str
    end: str
    days: int
    n_valid_days: int
    n_def_c3: int


class Result(ExperimentResult):
    cut_3d_hot: float
    round5_run: str
    stops: list[Stop]


def run(config: Config) -> Result:
    st = rs.latest("round5_dev")
    c3 = float(next(f for f in st["fleets"] if f["fleet"] == "hot")["cut_3d"])
    sc = rc._sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=wh.build_fold(c, wh.Config(history_year=config.history_year, scored_year=config.scored_year, history_root=config.history_root, scored_root=config.scored_root)))  # fmt: skip
    sim = rc.Sim(b)
    valid = ~np.isnan(sim.x) & sim.en
    idx = sim.index
    out = []
    for u, on, en in b.ctx.scored[["unit", "onset", "end"]].itertuples(index=False):
        j = sim.cols.index(u)
        w = (idx >= on) & (idx <= en)
        v = valid[w, j]
        out.append(Stop(unit=str(u), onset=str(on.date()), end=str(en.date()), days=int((en - on).days + 1),
                        n_valid_days=int(v.sum()), n_def_c3=int((v & (sim.x[w, j] < -c3)).sum())))  # fmt: skip
    return Result(cut_3d_hot=c3, round5_run=st["_run"], stops=out)
