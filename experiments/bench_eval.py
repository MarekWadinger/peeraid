"""Unified benchmark: every method on one labelled fleet, nominal and rate-matched (see ``bench_core``)."""

import importlib.util
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("bench_core.py")
    spec = importlib.util.spec_from_file_location("experiments.bench_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleet: str
    eps: Annotated[list[float], Field(min_length=1)] = [0.1, 0.25, 0.5, 1.0]
    n_boot: PositiveInt = 2000
    skip: list[str] = []
    """Method names left out (smoke tests only)."""
    only: list[str] = []
    """If given, run only these methods (smoke tests only)."""
    matched: bool = True


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    method: str
    role: str
    source: str
    flag: str
    mode: str
    """"published" (eps-independent operating point), "nominal" (budget / eps mapped) or "matched"."""
    eps: float | None
    knob: float | None
    info: dict[str, Any]
    metrics: dict[str, Any]
    unit_false: list[int]
    unit_open: list[int]


class Test(_S):
    eps: float
    reference: str
    method: str
    recall_ref: float
    recall_method: float
    diff: float
    """recall(reference) - recall(method); positive = the reference detects more."""
    ci_lo: float
    ci_hi: float
    n_open_ref: int
    n_open_method: int
    ok_ref: bool
    ok_method: bool


class Result(ExperimentResult):
    fleet: str
    domain: str
    label_type: str
    hist_end: str
    mon_end: str
    n_units: int
    n_units_total: int
    unit_years: float
    n_episodes: int
    n_by_dur: dict[str, int]
    units: list[str]
    rows: list[Row]
    tests: list[Test]
    seconds: dict[str, float]
    not_applicable: dict[str, str]


def run(config: Config) -> Result:
    c = _core()
    b = c.Bench(config.fleet)
    ms = [m for m in c.methods() if m.name not in config.skip and (not config.only or m.name in config.only)]
    rows: list[Row] = []
    tests: list[Test] = []
    seconds: dict[str, float] = {}
    matched_rows: dict[tuple[float, str], tuple[dict[str, Any], int, bool]] = {}

    def add(m: Any, name: str, mode: str, eps: float | None, out: Any, knob: float | None = None,
            info: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        met, f, o = c.score(b, out, eps if eps is not None else c.PRIMARY_EPS, m.score)
        rows.append(Row(method=name, role=m.role, source=m.source, flag=c.flag(name, config.fleet), mode=mode,
                        eps=eps, knob=knob, info=info or {}, metrics=met, unit_false=f, unit_open=o))  # fmt: skip
        return met

    for m in ms:
        t0 = time.time()
        if not m.eps_mapped:
            add(m, m.name, "published", None, m.nominal(b, c.PRIMARY_EPS))
        else:
            for eps in config.eps:
                add(m, m.name, "nominal", eps, m.nominal(b, eps))
        seconds[f"{m.name}:nominal"] = time.time() - t0
    if config.matched:
        done: set[str] = set()
        for m in ms:
            name = m.group or m.name
            if not m.matched or m.knob is None or name in done:
                continue
            done.add(name)
            t0 = time.time()
            lo, hi, inc, lg = m.bracket
            for eps in config.eps:
                target = b.target_openings(eps)
                x, out, n_open, ok = c.match_rate(lambda k, m=m, eps=eps: m.knob(b, eps, k), target, lo, hi, inc, lg)
                met = add(m, name, "matched", eps, out, knob=float(x),
                          info={"target": float(target), "n_open": int(n_open), "ratio": float(n_open / target),
                                "ok": bool(ok)})  # fmt: skip
                matched_rows[(eps, name)] = (met, int(n_open), bool(ok))
            seconds[f"{name}:matched"] = time.time() - t0
        scored = b.scored_units
        if len(scored):
            for eps in config.eps:
                for ref in c.REFERENCES:
                    if (eps, ref) not in matched_rows:
                        continue
                    mr, nr, okr = matched_rows[(eps, ref)]
                    for (e2, name), (mm, nm, okm) in matched_rows.items():
                        if e2 != eps or name == ref:
                            continue
                        d, lo_ci, hi_ci = c.paired_bootstrap(np.asarray(mr["ttd"]), np.asarray(mm["ttd"]), scored,
                                                             config.n_boot)  # fmt: skip
                        tests.append(Test(eps=eps, reference=ref, method=name, recall_ref=float(mr["recall"]),
                                          recall_method=float(mm["recall"]), diff=d, ci_lo=lo_ci, ci_hi=hi_ci,
                                          n_open_ref=nr, n_open_method=nm, ok_ref=okr, ok_method=okm))  # fmt: skip
    dom, lab, _ = c.FLEETS[config.fleet]
    ctx = b.ctx
    return Result(
        fleet=config.fleet, domain=dom, label_type=lab, hist_end=str(b.fold.hist_end.date()),
        mon_end=str(b.fold.X.index[-1].date()), n_units=len(ctx.units), n_units_total=int(b.fold.X["Values"].shape[1]),
        unit_years=float(ctx.unit_years), n_episodes=len(ctx.scored),
        n_by_dur={k: int((b.dur_bin == k).sum()) for k in ("1", "2-6", "ge7")}, units=ctx.units, rows=rows,
        tests=tests, seconds=seconds, not_applicable=c.NOT_APPLICABLE,
    )  # fmt: skip
