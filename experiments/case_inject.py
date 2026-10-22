"""SolarEdge case study, secondary check: the same frozen methods on the real fleet with INJECTED faults (jpv protocol).

``jpv_core.build_case(Fold("se", ...), "std", seed)``: ``episodes.inject_pv_episodes`` (faulty share 0.04) into the real
SolarEdge energies, history = first ``history_days`` rows, seeds 0-9. The injected labels are the ONLY labels in
the case study; the real fleet's own events stay unlabelled inside the data, so false-alarm rates here are upper bounds.
Kept apart from ``case_main`` (label-free). Per seed, method and epsilon: ``jam_core.score_full`` (lag 2 d, grace 2 d).
"""

import importlib.util
from pathlib import Path
from typing import Any

from pydantic import PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("case_core.py")
    spec = importlib.util.spec_from_file_location("experiments.case_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


KEEP = ("n_open", "n_false", "n_episodes", "n_detected", "recall", "precision", "f1", "ewr", "ttd_median", "ttd_p90",
        "far_day", "mar", "aad", "alarm_day_share", "unit_years")  # fmt: skip


class Config(ExperimentConfig):
    history_days: PositiveInt = 60
    share: float = 0.04
    eps: list[float] = [0.1, 0.25, 0.5, 1.0]
    amr_sb: str
    amr_fast: str
    ctl_key: str
    rq_window: PositiveInt = 30
    classifier: str = "K Nearest Neighbors"
    c0: float = 0.0046
    k: float = 3.0
    refit: PositiveInt = 7


class Result(ExperimentResult):
    seeds_run: list[int]
    rows: list[dict[str, Any]]


def run(config: Config) -> Result:
    core = _core()
    c = core.c
    p = config.model_dump()
    rows: list[dict[str, Any]] = []
    for seed in config.seeds:
        fcfg = c._jpv.Fold("se", "all", "2021-06-17", "", "2022-02-16", share=config.share)
        fold = c.jpv_fold(fcfg, seed)
        ctx = c.context(fold)
        yframe = core.with_yields(fold.X["Values"])
        for o in core.run_methods(fold, yframe, p, config.eps):
            m = c.score_full(o.alarms, o.tickets, fold, ctx)
            rows.append({"seed": seed, "method": o.method, "group": o.group, "eps": o.eps, "status": o.status,
                         "n_units": len(ctx.units), "metrics": {k: float(m[k]) for k in KEEP}})  # fmt: skip
    return Result(seeds_run=list(config.seeds), rows=rows)
