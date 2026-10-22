"""simple: the simple fleet rule against rule_xy, peers_leloux, amr_fast and ticket_controller on one benchmark fleet.

EXPLORATORY (every fleet was seen before); pre-statement ``simple_prestatement.md``. One fleet per run (wrappers
``simple_bench_<fleet>.py``). Modes: ``default`` (each method at its published / frozen default; the simple rule at
W 90, D_big 0.5, D_small 0.05, n 7), ``matched`` (label-free bisection to eps openings per unit-year: D_small with
D_big = 10 D_small for the simple rule, the method's knob for the others) and ``sens`` (grid W x D_small x n, the
simple rule only, sensitivity not headline). Raw material for the paired unit x month block bootstrap
(``simple_summarise.py``): per-opening and per-episode records and the unit-years of every (unit, month) cell.
"""

import time
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("simple_core.py")
    spec = importlib.util.spec_from_file_location("experiments.simple_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleet: str
    eps: Annotated[list[float], Field(min_length=1)] = [0.25, 0.5, 1.0]
    references: list[str] = ["rule_xy", "peers_leloux", "amr_fast", "ticket_controller"]
    sensitivity: bool = True


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    method: str
    mode: str
    eps: float | None
    knob: float | None
    params: dict[str, float]
    metrics: dict[str, float]
    ok: bool | None
    tickets: dict[str, list[float]]
    episodes: dict[str, list[float]]


class Result(ExperimentResult):
    fleet: str
    domain: str
    label_type: str
    hist_end: str
    n_units: int
    unit_years: float
    n_episodes: int
    n_valid_hist_days_median: float
    offset: dict[str, float]
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    rows: list[Row]
    seconds: dict[str, float]


def _metrics(c: Any, sc: Any, b: Any, out: Any, eps: float | None) -> tuple[dict[str, float], dict, dict]:
    m, _, _ = c.score(b, out, eps if eps is not None else c.PRIMARY_EPS, None)
    ttd = np.asarray(m["ttd"])
    ep = sc.episode_table(b, [int(v) for v in ttd])
    short = ep["dur"].to_numpy() <= 6
    det = ep["det"].to_numpy()
    flags = sc.ticket_flags(c, b, out[1])
    if int(flags["false"].sum()) != m["n_false"] or int(flags["false_ex"].sum()) != m["n_false_exempt"]:
        raise RuntimeError("ticket flags disagree with jam_core.score_tickets")
    keep = ("n_open", "n_false", "n_false_exempt", "n_episodes", "n_detected", "recall", "precision", "f1",
            "ttd_median",
            "ttd_p90", "far_day", "false_rate_raw", "false_rate_exempt", "open_rate", "unit_years")  # fmt: skip
    met = {k: float(m[k]) for k in keep}
    met["recall_short"] = float(det[short].mean()) if short.any() else float("nan")
    met["n_short"] = float(short.sum())
    tk = {k: [float(v) for v in flags[k].to_numpy()] for k in flags.columns}
    es = {k: [float(v) for v in ep[k].to_numpy()] for k in ep.columns}
    return met, tk, es


def run(config: Config) -> Result:
    sc = _core()
    c = sc.bench_core()
    b = c.Bench(config.fleet)
    groups = c._jreal.GROUPS
    rows: list[Row] = []
    seconds: dict[str, float] = {}
    methods = {m.name: m for m in c.methods()}

    def simple_out(**p: Any) -> Any:
        return c._alarm_out(c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, groups, **p)))

    def add(name: str, mode: str, eps: float | None, out: Any, knob: float | None = None, params: Any = None,
            ok: bool | None = None, store: bool = True) -> None:  # fmt: skip
        met, tk, es = _metrics(c, sc, b, out, eps)
        rows.append(Row(method=name, mode=mode, eps=eps, knob=knob, params=params or {}, metrics=met, ok=ok,
                        tickets=tk if store else {}, episodes=es if store else {}))  # fmt: skip

    t0 = time.time()
    add("simple", "default", None, simple_out(), params={k: float(v) for k, v in sc.DEFAULTS.items()})
    for name in config.references:
        m = methods[name]
        add(name, "default", c.PRIMARY_EPS, m.nominal(b, c.PRIMARY_EPS))
    seconds["default"] = time.time() - t0

    t0 = time.time()
    for eps in config.eps:
        target = b.target_openings(eps)
        x, out, n_open, ok = c.match_rate(
            lambda k: simple_out(d_small=k, d_big=10.0 * k), target, 0.003, 0.3, False, True
        )
        add("simple", "matched", eps, out, knob=float(x), ok=bool(ok),
            params={"d_small": float(x), "d_big": float(10.0 * x), "window": 90.0, "n": 7.0})  # fmt: skip
        for name in config.references:
            m = methods[name]
            if m.knob is None:
                continue
            lo, hi, inc, lg = m.bracket
            x, out, n_open, ok = c.match_rate(lambda k, m=m, eps=eps: m.knob(b, eps, k), target, lo, hi, inc, lg)
            add(name, "matched", eps, out, knob=float(x), ok=bool(ok))
    seconds["matched"] = time.time() - t0

    if config.sensitivity:
        t0 = time.time()
        for w in sc.SENS_W:
            for d in sc.SENS_D:
                for n in sc.SENS_N:
                    p = {"window": w, "d_small": d, "n": n}
                    add(
                        "simple", "sens", None, simple_out(**p), params={k: float(v) for k, v in p.items()}, store=False
                    )
        seconds["sens"] = time.time() - t0

    dom, lab, _ = c.FLEETS[config.fleet]
    nv = b.ctx.hist["Values"].notna().sum()
    return Result(
        fleet=config.fleet, domain=dom, label_type=lab, hist_end=str(b.fold.hist_end.date()), n_units=len(b.ctx.units),
        unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
        n_valid_hist_days_median=float(nv[b.ctx.units].median()),
        offset=sc.offset_stat(b.ctx.hist, groups, b.ctx.units), months=list(b.ctx.months), units=list(b.ctx.units),
        cell_years=sc.cell_years(b), rows=rows, seconds=seconds,
    )  # fmt: skip
