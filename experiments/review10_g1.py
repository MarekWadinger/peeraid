# type: ignore
# ruff: noqa: E501, B023, E731
"""G1 of ``review10_prestatement.md``: sensitivity of the one-day against three-day result to the Hill of Towie label rule.

As ``review3_wind`` (A1; same harness, strict credit, exempt convention, log-bisection matching of ours 1 d and ours 3 d to the duration rule's
exempt false count re-done per variant, n_def with the variant's matched three-day cut) but the variable is the label rule instead of the floor:
Hill of Towie fault runs and exempt runs are both rebuilt with merge gap in {1, 6, 24} h and dominance {plurality, majority} (``merge_hours`` and
``dominance`` of ``hill_of_towie_fault_labels`` / ``load_hill_of_towie``; a fault plurality without a majority is cls "mixed", exempt, with the usual
2 grace days). Penmanshiel and Kelmarsh stay at their published labels (24 h floor), run once and reused in every pooled variant.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.datasets import (
    EXTERNAL_DIR,
    HOT_HELDOUT,
    cubico_fault_labels,
    hill_of_towie_fault_labels,
    load_hill_of_towie,
)
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _sib("review_core")
tc, _sb, Row = rc.tc, rc._sb, rc.Row
EXEMPT_CLS = ["commanded", "grid", "environment", "unavailable", "mixed"]


class Config(ExperimentConfig):
    merge_hours: list[int] = [1, 6, 24]
    dominance: list[str] = ["plurality", "majority"]
    cubico: list[str] = ["penmanshiel", "kelmarsh"]
    # None: the duration rule at its published setting (the plan). A number: the duration rule tuned to that many exempt
    # false alarms per turbine-year (``review_core.rule_xy_out``), so every count matched to it sits at that budget.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    variant: str
    merge_hours: int
    dominance: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    dur_days: list[int]
    n_def: list[int]
    c3: float | None
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    label_counts: list[dict]
    seconds: float


def hot_exempt(jam, years, root, index, units, merge_hours, dominance):
    _, events = load_hill_of_towie(years=years, root=root, merge_hours=float(merge_hours), dominance=dominance)
    events = events[events["cls"].isin(EXEMPT_CLS)]
    out = pd.DataFrame(False, index=index, columns=units)
    g = pd.Timedelta(days=jam.GRACE)
    for unit, onset, end in events[["unit", "onset", "end"]].itertuples(index=False):
        if unit in out.columns:
            out.loc[onset - g : end + g, unit] = True
    return out


def hot_fold(c, merge_hours, dominance):
    jam = c._jam
    rl = hill_of_towie_fault_labels(merge_hours=float(merge_hours), dominance=dominance)
    X = rl.X
    cols = X["Values"].columns
    ex = None
    for years, root in (
        ([2016, 2017, 2018, 2019], EXTERNAL_DIR / HOT_HELDOUT),
        ([2020, 2021, 2022, 2023, 2024], EXTERNAL_DIR),
    ):
        part = hot_exempt(jam, years, root, X.index, cols, merge_hours, dominance)
        ex = part if ex is None else (ex | part)
    hist_end = X.index[0] + pd.DateOffset(years=1)
    tag = f"m{merge_hours}_{dominance}"
    return jam._slice("hot", tag, X, rl.episodes, rl.lost_energy, hist_end, X.index[-1], "string", ex, "v6"), len(
        rl.episodes
    )


def cubico_fold(c, farm):
    jam = c._jam
    rl = cubico_fault_labels(farm, min_hours=24.0, root=jam.DATA)
    X = rl.X
    start = pd.Timestamp("2016-05-01") if farm == "kelmarsh" else X.index[0]
    last = pd.Timestamp("2023-12-31") if farm == "penmanshiel" else X.index[-1]
    X = X.loc[X.index >= start]
    ep = rl.episodes[rl.episodes["onset"] >= start]
    hist_end = start + pd.DateOffset(years=1)
    ex = jam.cubico_exempt(farm, X.index, X["Values"].columns)
    return jam._slice(farm, "published", X, ep, rl.lost_energy, hist_end, last, "string", ex, "heldout")


def one(c, sc, name, fold, variant, merge_hours, dominance, budget=None):
    b = c.Bench(name, fold=fold)
    units = b.ctx.units
    sim = rc.Sim(b)
    rows: list = []
    ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
    t_rxy = int(
        rc.add(rows, c, sc, b, "rule_xy", "published", rc.rule_xy_out(c, sc, b, budget), under=False)["n_false_exempt"]
    )
    knobs = {}
    for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
        x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET)
        knobs[nm] = float(x)
        rc.add(rows, c, sc, b, nm, "matched:rule_xy", out, knob=float(x), ok=ok, under=False,
               params={"cut": float(x), "target_false_exempt": float(t_rxy), "realised_false_exempt": float(n)})  # fmt: skip
    sc_ep = b.ctx.scored
    dur = [int((e - o).days) + 1 for o, e in sc_ep[["onset", "end"]].itertuples(index=False)]
    c3 = knobs["ours_3d"]
    n_def = []
    idx = sim.index
    for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
        j = sim.cols.index(u)
        m = (idx >= o) & (idx <= e)
        xs = sim.x[m, j]
        n_def.append(int(((~np.isnan(xs)) & sim.en[m, j] & (xs < -c3)).sum()))
    return Fleet(fleet=name, variant=variant, merge_hours=merge_hours, dominance=dominance, n_units=len(units),
                 unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep), months=list(b.ctx.months), units=list(units),
                 cell_years=sc.cell_years(b), dur_days=dur, n_def=n_def, c3=c3, rows=rows)  # fmt: skip


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets, counts = [], []
    for farm in config.cubico:
        fleets.append(one(c, sc, farm, cubico_fold(c, farm), "published", 0, "published", config.budget_false))
    for m in config.merge_hours:
        for d in config.dominance:
            fold, n_all = hot_fold(c, m, d)
            f = one(c, sc, "hot", fold, f"m{m}_{d}", m, d, config.budget_false)
            counts.append({"variant": f.variant, "n_fault_episodes_all_years": n_all, "n_scored": f.n_episodes})
            fleets.append(f)
    return Result(fleets=fleets, label_counts=counts, seconds=time.time() - t0)
