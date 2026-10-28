# type: ignore
# ruff: noqa: E501
"""Analysis F (``review_analyses_prestatement.md``): PV injected recall under two credit rules, same matched points.

Option A alarm types (outage rolling, persistent frozen) on the injected copies of ``types_pv`` (same injectors, seeds,
eligible units, matching of the outage / persistent cut to each competitor's clean-fleet opening count). Competitors at
published settings (``v6_pv`` code). Every fault is recorded under (a) ``detected`` (an alarm already open at the onset
counts, ``simple_inject._score``) and (b) ``new_opening`` (a NEW opening in [onset, window end], the wind rule). Ramps are
scored on the persistent type (the slow-loss report line is not an alarm). EXPLORATORY: both fleets were seen before.
Not an experiment itself: wrappers ``review_pv_9069`` / ``review_pv_7333``.
"""

import importlib.util
from functools import partial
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


tp = _load("types_pv")
_orig = tp._unit_alarm_episodes


def _split(*a, **k):
    k.pop("baseline", None)
    return _orig(*a, outage_baseline="rolling", persistent_baseline="frozen", **k)


tp._unit_alarm_episodes = _split
si, v6p, tc = tp.si, tp.v6p, tp.tc
COMPETITORS = tp.COMPETITORS
TYPE_OF = {"outage": "outage", "step": "persistent", "ramp": "persistent"}


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    per_step: int = 2
    per_ramp: int = 2
    per_outage: int = 4


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fault(_S):
    fleet: str
    seed: int
    method: str
    kind: str
    depth: float
    duration: int
    detected: bool
    new_opening: bool
    delay: float | None


class Matched(_S):
    fleet: str
    competitor: str
    type: str
    knob: float
    target: int
    n_open: int


class Result(ExperimentResult):
    faults: list[Fault]
    matched: list[Matched]
    n_clean_open: dict[str, int]


def _competitor_episodes(Y):
    return {
        "rule_xy": si._episodes_xy(Y),
        "peers_leloux": v6p._leloux_episodes(Y),
        "ali_peer_index": v6p._ali_episodes(Y),
        "v2021": v6p._v2021_episodes(Y),
    }


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    faults, matched, n_clean = [], [], {}
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        counts = {m: v6p._count(ep, X, ok) for m, ep in _competitor_episodes(X).items()}
        for m, n in counts.items():
            n_clean[f"{fleet}:{m}"] = int(n)
        knobs = {}
        for typ, bracket in (("outage", tp.D_BIG_BRACKET), ("persistent", tp.D_SMALL_BRACKET)):
            for comp in COMPETITORS:
                x, n = tc.match_count(partial(tp._n_open, X, typ, ok), counts[comp], bracket)
                knobs[(typ, comp)] = x
                matched.append(Matched(fleet=fleet, competitor=comp, type=typ, knob=x, target=counts[comp], n_open=n))
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                idx, valid = Y.index, Y["Values"].notna()
                typ = TYPE_OF[kind]
                eps = {"ours": tp._episodes(Y, typ, ok, None)}
                eps |= {f"matched:{c}": tp._episodes(Y, typ, ok, knobs[(typ, c)]) for c in COMPETITORS}
                eps |= _competitor_episodes(Y)
                for method, e in eps.items():
                    for f in fl:
                        r = si._score(e, idx, f, valid[f[0]].to_numpy(), 1.0)
                        faults.append(Fault(fleet=fleet, seed=seed, method=method, kind=kind, depth=f[2], duration=f[3],
                                            detected=bool(r["detected"]), new_opening=bool(r["new_opening"]), delay=r["delay"]))  # fmt: skip
    return Result(faults=faults, matched=matched, n_clean_open=n_clean)
