# type: ignore
# ruff: noqa: E501, B023, E731
"""H5, H6, H7 of ``review13_prestatement.md`` (Hill of Towie, Penmanshiel, Kelmarsh; development years, published labels, 293 stops).

Harness as ``review11`` / A1: ours 1 d / 2 d / 3 d (outage alarm, rolling baseline) matched to the duration rule's (``rule_xy``, gate on, as published) exempt
false count. H5: three validity variants of OUR alarm's peer residuals, built privately here from ``peer_residuals`` (no library change): ``ref`` gate on
(published), ``a`` gate off, ``b`` gate on except a unit-day with d <= -0.9 (and a positive peer median) stays valid. History, baselines (recomputed in
``_simulate``) and everything else unchanged; the matching target stays the published duration rule's count. H6: k = 2 at the same target (variant ``ref``,
mode ``matched:rule_xy``) and 1 d / 2 d / 3 d at 2.0 total openings per turbine-year (mode ``open:2.0``, as review12). H7: label-free deficit days = valid days
inside the stop with d <= -0.9 (``n_def9``); the ``ref`` 1 d and 3 d rows carry the start-under-open-alarm counts of their misses.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import peer_residuals
from anomalydetection.simple_rule import _simulate


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r12 = _sib("review12")
r11 = r12.r11
rc, w3, tc = r11.rc, r11.w3, r11.tc
Row = rc.Row
VARIANTS = ("ref", "a", "b")


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    open_budget: float = 2.0
    # None: the duration rule at its published setting (the plan). A number: the duration rule tuned to that many exempt
    # false alarms per turbine-year (``review_core.rule_xy_out``), so every count matched to it sits at that budget.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    variant: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    dur_days: list[int]
    n_def: list[int]
    n_def9: list[int]
    c3: float | None
    n_valid_days_in_stops: list[int]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


class VSim(rc.Sim):
    """``review_core.Sim`` with a validity variant of the peer residuals (``ref`` reproduces ``Sim`` exactly)."""

    def __init__(self, b, variant: str, window: int = 90, d_small: float = 0.05, n: int = 7) -> None:
        full = pd.concat([b.ctx.hist, b.ctx.mon])
        r = peer_residuals(full, "Values", "string", variant != "a")
        if variant == "b":
            r0 = peer_residuals(full, "Values", "string", False)
            r = r.fillna(r0.where(r0 <= -0.9))
        self.index, self.cols, self.n_hist = r.index, list(r.columns), len(b.ctx.hist)
        self.d = r.to_numpy(dtype=float)
        self.x = _simulate(self.d, self.n_hist, window, 0.5, d_small, n, freeze=False)[2]
        valid = ~np.isnan(self.d)
        self.en = (np.cumsum(valid, axis=0) > window) | (np.arange(len(r))[:, None] >= self.n_hist)


def one(c, sc, name: str, open_budget: float, budget: float | None = None) -> list[Fleet]:
    fold = w3.hot_fold(c, 24, {}) if name == "hot" else w3.cubico_fold(c, name, 24)
    b = c.Bench(name, fold=fold)
    sc_ep = b.ctx.scored
    uy = float(b.ctx.unit_years)
    dur = [int((e - o).days) + 1 for o, e in sc_ep[["onset", "end"]].itertuples(index=False)]
    base: list = []
    m_rxy = rc.add(base, c, sc, b, "rule_xy", "published", rc.rule_xy_out(c, sc, b, budget), under=False)
    t_rxy = int(m_rxy["n_false_exempt"])
    out_f = []
    for variant in VARIANTS:
        sim = VSim(b, variant)
        ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
        rows = list(base)
        knobs, outs = {}, {}
        ks = (1, 2, 3) if variant == "ref" else (1, 3)
        for k in ks:
            nm = f"ours_{k}d"
            x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET)
            if not ok:
                x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET_EXT)
            knobs[nm], outs[nm] = float(x), out
            rc.add(rows, c, sc, b, nm, "matched:rule_xy", out, knob=float(x), ok=ok, under=(variant == "ref" and k != 2),
                   params={"cut": float(x), "target_false_exempt": float(t_rxy), "realised_false_exempt": float(n)})  # fmt: skip
        if variant == "ref":
            tgt = int(round(open_budget * uy))
            for k in (1, 2, 3):
                hi = rc.BRACKET[1]
                x, n, ok, out = r12.match_open(c, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET)
                if not ok:
                    hi = rc.BRACKET_EXT[1]
                    x, n, ok, out = r12.match_open(c, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET_EXT)
                rc.add(rows, c, sc, b, f"ours_{k}d", f"open:{open_budget}", out, knob=float(x), ok=ok, under=False,
                       params={"cut": float(x), "target_open": float(tgt), "realised_open": float(n), "bracket_hi": hi})  # fmt: skip
        c3 = knobs["ours_3d"]
        n_def, n_def9, n_val = [], [], []
        for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
            j = sim.cols.index(u)
            m = (sim.index >= o) & (sim.index <= e)
            xs, ds_ = sim.x[m, j], sim.d[m, j]
            n_def.append(int(((~np.isnan(xs)) & sim.en[m, j] & (xs < -c3)).sum()))
            n_def9.append(int((~np.isnan(ds_) & (ds_ <= -0.9)).sum()))
            n_val.append(int((~np.isnan(ds_)).sum()))
        out_f.append(Fleet(fleet=name, variant=variant, n_units=len(b.ctx.units), unit_years=uy, n_episodes=len(sc_ep), months=list(b.ctx.months),
                           units=list(b.ctx.units), dur_days=dur, n_def=n_def, n_def9=n_def9, c3=c3, n_valid_days_in_stops=n_val, rows=rows))  # fmt: skip
    return out_f


def run(config: Config) -> Result:
    t0 = time.time()
    sc = r11._sb._core()
    c = sc.bench_core()
    fleets = [f for name in config.fleets for f in one(c, sc, name, config.open_budget, config.budget_false)]
    return Result(fleets=fleets, seconds=time.time() - t0)
