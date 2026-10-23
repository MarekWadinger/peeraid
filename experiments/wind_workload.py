# type: ignore
# ruff: noqa: E501, B023
"""Wind workload fit of the persistent alarm (``wind_workload_prestatement.md``): D_small set label-free on the history year.

Per fleet: smallest D_small on the grid 0.05..0.50 (step 0.01) whose history-year openings (outage + persistent, outage at
D_big 0.5) are <= 3.3 per turbine-year; frozen; run forward on the v6 fold. Reports outage-only, persistent-only and combined
rows (same harness as ``types_wind``), and the combined alarm with D_small matched (log bisection, D_big stays 0.5) to each
competitor's false-alarm count. EXPLORATORY: every fleet was seen before.
"""

import importlib.util
import time
from pathlib import Path

import pandas as pd

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")

TARGET = 3.3
GRID = [round(0.05 + 0.01 * i, 2) for i in range(45)]
GRID[-1] = 0.49  # the library needs d_small < d_big = 0.5
BRACKET = (0.05, 0.49)


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    competitors: list[str] = ["rule_xy", "peers_leloux", "v2021"]


class Fleet(_sb._S):
    fleet: str
    d_small: float
    grid_reached: bool
    hist_unit_years: float
    hist_rate_by_d: dict[str, float]
    n_units: int
    unit_years: float
    months: list[str]
    units: list[str]
    rows: list[_sb.Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    out = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units, hist_end = list(b.ctx.units), b.fold.hist_end
        y = b.ctx.hist.xs("Values", level=0, axis=1).astype(float)[units]
        valid = y.notna()
        hist_uy = float((valid.cumsum() > 90).where(valid, False).sum().sum() / 365.25)  # post warm-up observed days

        # 1. label-free: history year only (no monitor data passed)
        rate = {}
        for d in GRID:
            ep = unit_alarm_episodes(b.ctx.hist, None, d_big=0.5, d_small=d, groups="string")
            ep = ep[ep["unit"].isin(units) & (ep["open"] < hist_end)]
            rate[f"{d:.2f}"] = len(ep) / hist_uy
        ok = [d for d in GRID if rate[f"{d:.2f}"] <= TARGET]
        d_small = ok[0] if ok else GRID[-1]

        def eps(d_small_):
            e = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=0.5, d_small=d_small_, groups="string")
            return e[e["unit"].isin(units)]

        def outs(e):
            idx = b.ctx.mon.index
            fo = c._alarm_out(c._units(b, tc.alarm_frame(e[e["type"] == "outage"], idx, units)))
            fp = c._alarm_out(c._units(b, tc.alarm_frame(e[e["type"] == "persistent"], idx, units)))
            tk = pd.concat([fo[1], fp[1]], ignore_index=True)
            return {"outage": fo, "persistent": fp, "combined": (fo[0] | fp[0], tk)}

        rows = []

        def add(method, mode, o, knob=None, params=None, ok_=None):
            met, tk, es = _sb._metrics(c, sc, b, o, None)
            rows.append(_sb.Row(method=method, mode=mode, eps=None, knob=knob, params=params or {}, metrics=met,
                                ok=ok_, tickets=tk, episodes=es))  # fmt: skip
            return met

        e = eps(d_small)
        o = outs(e)
        for kind in ("outage", "persistent", "combined"):
            add(kind, "frozen", o[kind], d_small, {"d_small": d_small, "d_big": 0.5})

        # 2. combined alarm matched to each competitor's false-alarm count (d_small bisected, d_big stays 0.5)
        v21 = _w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
        methods = {m.name: m for m in c.methods()}
        pub = {n: methods[n].nominal(b, c.PRIMARY_EPS) for n in config.competitors if n != "v2021"}
        pub["v2021"] = c._alarm_out(c._units(b, v21))
        cache = {}

        def false_count(d):
            if d not in cache:
                cache[d] = int(sc.ticket_flags(c, b, outs(eps(d))["combined"][1])["false_ex"].sum())
            return cache[d]

        for comp in config.competitors:
            met = add(comp, "published", pub[comp])
            target = int(met["n_false_exempt"])
            x, n = tc.match_count(false_count, target, BRACKET)
            ok_ = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
            add("combined", f"matched:{comp}", outs(eps(x))["combined"], x,
                {"d_small": x, "target_false_exempt": float(target), "realised_false_exempt": float(n)}, ok_)  # fmt: skip
        out.append(Fleet(fleet=name, d_small=d_small, grid_reached=bool(ok), hist_unit_years=hist_uy,
                         hist_rate_by_d=rate, n_units=len(units), unit_years=float(b.ctx.unit_years),
                         months=list(b.ctx.months), units=units, rows=rows))  # fmt: skip
    return Result(fleets=out, seconds=time.time() - t0)
