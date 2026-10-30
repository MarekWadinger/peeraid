# type: ignore
# ruff: noqa: E501
"""B1 of ``review4_prestatement.md``: masked-outage recall when the lasting step is repaired after L days (PVDAQ 9069, 7333).

As ``decoupling_pv`` (E1): masked case = a 5/10/20/30 % step (2 units each) from t0 in the first 30 follow-up days and, on the same
unit, a 1- or 2-day outage (yield 0) at t0 + delta. Change: the step ENDS after L days (``f[t0:t0+L] = 1 - depth``); delta is uniform in
[10, L - 3] (L = 20: [10, 17]); L = 0 denotes the E1 reference (step to the end of the year, delta in [10, 60]). Control: outage-only copy
(``simple_inject._inject``). Methods at their published settings (no matching): dec, comb, reflash (k = 1), dur, lel1, ali.
Credit: a NEW opening of the unit in [outage onset, onset + 3 d]. Run with ``make experiment EXP=review4_pv``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


dp = _load("decoupling_pv")
si = dp.si
HIST = si.HIST


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    per_depth: int = 2
    lengths: list[int] = [20, 40, 60, 90, 0]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Hit(_S):
    fleet: str
    seed: int
    method: str
    length: int
    arm: str
    depth: float
    duration: int
    delta: int
    hit: bool


class Result(ExperimentResult):
    hits: list[Hit]
    n_eligible: dict[str, int]


def inject(X, rng, ok, per_depth, length: int):
    spec = [(d, 1 + r) for d in si.STEP_DEPTHS for r in range(per_depth)]
    units = rng.choice(ok, size=len(spec), replace=False)
    Y = X.copy()
    n = len(X)
    fl = []
    hi_delta = 60 if length == 0 else length - 3
    for u, (depth, T) in zip(units, spec, strict=True):
        t0 = HIST + int(rng.integers(0, 30))
        delta = int(rng.integers(10, hi_delta + 1))
        on = t0 + delta
        f = np.ones(n)
        f[t0 : (n if length == 0 else t0 + length)] = 1 - depth
        f[on : on + T] = 0.0
        Y[("Values", str(u))] = Y[("Values", str(u))] * f
        fl.append((str(u), depth, T, delta, on))
    return Y, fl


def episodes(Y, ok) -> dict[str, pd.DataFrame]:
    return {
        "dec": dp.dec_episodes(Y, ok),
        "comb": dp.comb_episodes(Y, ok),
        "reflash": dp.reflash_episodes(Y, ok),
        "dur": dp.dur_episodes(Y, ok),
        "lel1": dp.lel1_episodes(Y, ok),
        "ali": dp.ali_episodes(Y, ok),
    }


def run(config: Config) -> Result:
    hits: list[Hit] = []
    n_elig: dict[str, int] = {}
    icfg = si.Config(per_step=config.per_depth, per_ramp=1, per_outage=4)
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        n_elig[fleet] = len(ok)
        for seed in config.seeds:
            copies = []
            Yo, flo = si._inject(X, "outage", np.random.default_rng(seed), ok, icfg)
            copies.append(("control", 0, Yo, [(u, 1.0, T, 0, on) for u, _, _, T, on, _ in flo]))
            for L in config.lengths:
                Y, fl = inject(X, np.random.default_rng([seed, L]), ok, config.per_depth, L)
                copies.append(("masked", L, Y, fl))
            for arm, L, Y, fl in copies:
                eps = episodes(Y, ok)
                idx = Y.index
                for m, ep in eps.items():
                    for u, depth, T, delta, on in fl:
                        day = idx[on]
                        h = dp._opens(ep, u, day, day + dp.OUT_WINDOW)
                        hits.append(Hit(fleet=fleet, seed=seed, method=m, length=L, arm=arm, depth=float(depth),
                                        duration=int(T), delta=int(delta), hit=len(h) > 0))  # fmt: skip
    return Result(hits=hits, n_eligible=n_elig)
