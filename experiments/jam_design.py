"""Design run: walk-forward grid of the adaptive-model + fixed-rule detectors and of ``ticket_controller`` (v3 method).

Every design fold (``jam_core.design_tasks``) is scored for every configuration of the pre-registered grid at every
epsilon: counts only (openings, false openings, exempt-adjusted false openings, episodes, detections, unit-years).
Selection and the walk-forward table: ``experiments/jam_summarise.py design``. Protocol:
``experiments/jam_preregistration.md``.
"""

import importlib.util
import time
from itertools import product
from pathlib import Path
from typing import Annotated, Any

from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("jam_core.py")
    spec = importlib.util.spec_from_file_location("experiments.jam_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    eps: Annotated[list[float], Field(min_length=1)] = [0.1, 0.25, 0.5, 1.0]
    only: list[str] = []
    """Restrict to fleets whose name contains one of these strings (empty = all)."""
    controller_stat: str = "daily_z"
    n_jobs: PositiveInt = 8
    amr: bool = True
    controller: bool = True
    rq: bool = False
    """Rolling empirical-quantile baseline grid (window 30 / 90 / 365)."""


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    method: str
    """"amr", "ctl" or "rq"."""
    key: str
    eps: float
    n_open: int
    n_false: int
    n_false_exempt: int
    n_episodes: int
    n_detected: int
    unit_years: float
    alpha: float | None = None
    resolvable: bool | None = None
    reachable: bool | None = None
    hist_rate: float | None = None
    """ticket_controller: fixed-cut opening rate at k_min on the history, per unit-year."""


class FoldResult(_S):
    fleet: str
    fold: str
    role: str
    n_units: int
    n_episodes: int
    unit_years: float
    hist_end: str
    seconds: float
    rows: list[Row]


class Result(ExperimentResult):
    folds: list[FoldResult]
    grid_amr: list[str]
    grid_ctl: list[str]


def amr_grid(c: Any) -> list[Any]:
    """Pre-registered adaptive-model grid (no-freeze: 2 x 3 x 2 x 4 x 2; freeze: reduced)."""
    A = c.Amr
    out = [A(f, w, False, xs, n, m) for f, w, xs, n, m in product(("sb", "fast"), (30, 60, 120), (False, True),
                                                                  (2, 3, 5, 7), (3, 7))]  # fmt: skip
    out += [A("sb", w, True, xs, n, m) for w, xs, n, m in product((30, 60, 120), (False, True), (3, 5), (3, 7))]
    out += [A("fast", w, True, xs, n, m) for w, xs, n, m in product((30, 60), (False, True), (3, 5), (3, 7))]
    return out


def fold_task(task: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    c = _core()
    out = []
    for fold in c.build_folds(task):
        t0 = time.time()
        ctx = c.context(fold)
        rows: list[dict[str, Any]] = []
        if len(ctx.scored) == 0 and fold.fleet not in ("2107",):
            pass
        for eps in cfg["eps"]:
            if cfg["amr"]:
                for spec in amr_grid(c):
                    _, tk, info = c.amr_run(fold, spec, eps)
                    s = c.score_tickets(tk, fold, ctx)
                    rows.append({"method": "amr", "key": spec.key, "eps": eps, "alpha": info["alpha"],
                                 "resolvable": info["resolvable"], **{k: s[k] for k in KEYS}})  # fmt: skip
            if cfg["rq"]:
                for w, n, m in product((30, 90, 365), (2, 3, 5, 7), (3, 7)):
                    _, tk, info = c.rq_run(fold, w, eps, n, m)
                    s = c.score_tickets(tk, fold, ctx)
                    rows.append({"method": "rq", "key": f"rq|W{w}|n{n}|m{m}", "eps": eps, "alpha": info["alpha"],
                                 "resolvable": info["resolvable"], **{k: s[k] for k in KEYS}})  # fmt: skip
            if cfg["controller"]:
                fs = c.scores(fold, cfg["controller_stat"], eps)
                for g in c.grid():
                    ok, hist_rate = c.reachable(fs, eps, g)
                    res = c.run_controller(fs, eps, g)
                    s = c.score_tickets(res.tickets, fold, ctx)
                    rows.append({"method": "ctl", "key": g.key, "eps": eps, "reachable": ok, "hist_rate": hist_rate,
                                 **{k: s[k] for k in KEYS}})  # fmt: skip
        out.append({"fleet": fold.fleet, "fold": fold.name, "role": fold.role, "n_units": len(ctx.units),
                    "n_episodes": len(ctx.scored), "unit_years": ctx.unit_years, "hist_end": str(fold.hist_end.date()),
                    "seconds": time.time() - t0, "rows": rows})  # fmt: skip
    return out


KEYS = ("n_open", "n_false", "n_false_exempt", "n_episodes", "n_detected", "unit_years")


def run(config: Config) -> Result:
    c = _core()
    tasks = c.design_tasks()
    if config.only:
        tasks = [
            t for t in tasks if any(o in str(t.get("name", t.get("fold", {}).get("fleet", ""))) for o in config.only)
        ]
    cfg = config.model_dump()
    done = Parallel(n_jobs=config.n_jobs, verbose=5)(delayed(fold_task)(t, cfg) for t in tasks)
    folds = [FoldResult(**{**f, "rows": [Row(**r) for r in f["rows"]]}) for batch in done for f in batch]  # type: ignore
    return Result(folds=folds, grid_amr=[a.key for a in amr_grid(c)] if config.amr else [],
                  grid_ctl=[g.key for g in c.grid()] if config.controller else [])  # fmt: skip
