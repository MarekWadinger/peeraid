"""v6 wind fleets: every method at its published setting, then the simple rule at each competitor's operating point.

Pipeline: ``research/PIPELINE_V6.md`` (fixed before any v6 run). One fleet per run (wrappers ``v6_wind_<fleet>.py``).
Fleets: ``hot`` = Hill of Towie 2016-2024 as ONE fleet (``hill_of_towie_fault_labels``), ``penmanshiel`` (to
2023-12-31), ``kelmarsh``; history = the first year, test = the rest, forward only (``bench_core`` / ``jam_core``
harness, labels from the operator status logs). Methods: the simple rule at its pre-stated defaults
(``simple_core.DEFAULTS``), ``rule_xy`` (Severiano-style) and ``peers_leloux`` at their published settings.
Operating point: D_small of the simple rule (D_big = 10 D_small) is found label-free by bisection so that its false
alarm count (exempt, as measured) equals the competitor's realised count; nothing else is tuned.
Raw material for the unit x month bootstrap (``v6_summarise.py``): per-opening and per-episode records and the
unit-years of every (unit, month) cell. EXPLORATORY: every fleet was seen by earlier work.
"""

import importlib.util
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from anomalydetection.datasets import EXTERNAL_DIR, HOT_HELDOUT, hill_of_towie_fault_labels
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

D_SMALL_BRACKET = (0.002, 0.5)
"""Bracket of D_small for the label-free match (D_big = 10 D_small stays below 5)."""
ITERS = 24


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Config(ExperimentConfig):
    fleet: Literal["hot", "penmanshiel", "kelmarsh"]
    competitors: list[str] = ["rule_xy", "peers_leloux"]


_sb = _sibling("simple_bench")
v6 = _sibling("v6_core")
Row = _sb.Row


class Result(ExperimentResult):
    fleet: str
    hist_end: str
    last_day: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    rows: list[Row]
    seconds: dict[str, float]


def hot_fold(c: Any):
    """Hill of Towie 2016-2024 as one fleet; exempt stops from both data roots; history = the first year."""
    jr, jam = c._jreal, c._jam
    rl = hill_of_towie_fault_labels()
    X = rl.X
    cols = X["Values"].columns
    ex = None
    for years, root in (
        ([2016, 2017, 2018, 2019], EXTERNAL_DIR / HOT_HELDOUT),
        ([2020, 2021, 2022, 2023, 2024], EXTERNAL_DIR),
    ):
        part = jr.hot_exempt(years, root, X.index, cols)
        ex = part if ex is None else (ex | part)
    hist_end = X.index[0] + pd.DateOffset(years=1)
    return jam._slice("hot", "v6", X, rl.episodes, rl.lost_energy, hist_end, X.index[-1], "string", ex, "v6")


def match_false(count_of: Any, target: int) -> tuple[float, int]:
    """D_small (log bisection) whose false count is closest to ``target`` (ties: fewer); falls as D_small grows."""
    lo, hi = np.log(D_SMALL_BRACKET[0]), np.log(D_SMALL_BRACKET[1])
    cache: dict[float, int] = {}

    def f(y: float) -> int:
        x = float(np.exp(y))
        if x not in cache:
            cache[x] = count_of(x)
        return cache[x]

    f(lo)
    f(hi)
    for _ in range(ITERS):
        mid = 0.5 * (lo + hi)
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    x, n = min(cache.items(), key=lambda kv: (abs(kv[1] - target), kv[1]))
    return x, n


def run(config: Config) -> Result:
    sc = _sibling("simple_core")
    c = sc.bench_core()
    b = c.Bench("hot", fold=hot_fold(c)) if config.fleet == "hot" else c.Bench(config.fleet)
    groups = c._jreal.GROUPS
    methods = {m.name: m for m in c.methods()}
    rows: list[Row] = []
    seconds: dict[str, float] = {}

    def simple_out(**p: Any) -> Any:
        return c._alarm_out(c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, groups, **p)))

    def add(
        name: str, mode: str, out: Any, params: dict[str, float], knob: float | None = None, ok: bool | None = None
    ):
        met, tk, es = _sb._metrics(c, sc, b, out, None)
        rows.append(Row(method=name, mode=mode, eps=None, knob=knob, params=params, metrics=met, ok=ok, tickets=tk,
                        episodes=es))  # fmt: skip

    t0 = time.time()
    add("simple", "published", simple_out(), {k: float(v) for k, v in sc.DEFAULTS.items()})
    for name in config.competitors:
        add(name, "published", methods[name].nominal(b, c.PRIMARY_EPS), {})
    v21 = c._alarm_out(
        c._units(b, v6.v2021_alarms(b.fold.X["Values"], b.n_hist, b.ctx.units).reindex(columns=b.ctx.units))
    )
    add("v2021", "published", v21, {"c0": v6.C0_2021})
    seconds["published"] = time.time() - t0

    t0 = time.time()
    for name in [*config.competitors, "v2021"]:
        ref = next(r for r in rows if r.method == name and r.mode == "published")
        target = int(ref.metrics["n_false_exempt"])

        def count_of(x: float) -> int:
            return int(sc.ticket_flags(c, b, simple_out(d_small=x, d_big=10.0 * x)[1])["false_ex"].sum())

        x, n = match_false(count_of, target)
        out = simple_out(d_small=x, d_big=10.0 * x)
        ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
        add("simple", f"matched:{name}", out, {"d_small": x, "d_big": 10.0 * x, "window": 90.0, "n": 7.0,
                                               "target_false_exempt": float(target), "realised_false_exempt": float(n)},
            knob=float(x), ok=ok)  # fmt: skip
    seconds["matched"] = time.time() - t0

    return Result(
        fleet=config.fleet, hist_end=str(b.fold.hist_end.date()), last_day=str(b.fold.X.index[-1].date()),
        n_units=len(b.ctx.units), unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
        months=list(b.ctx.months), units=list(b.ctx.units), cell_years=sc.cell_years(b), rows=rows, seconds=seconds,
    )  # fmt: skip
