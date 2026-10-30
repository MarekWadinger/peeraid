# type: ignore
# ruff: noqa: E501, B023, E731
"""A3 and the PV part of A4 of ``review3_prestatement.md``.

A3: PVDAQ 9069 and 7333 with the manuscript's injected faults (step, ramp, outage; ``simple_inject._inject``, per seed the generators and
counts of ``review_pv_core``), seeds 0-19. Ours = option A with BOTH alarms running (``unit_alarm_episodes``, outage rolling, lasting loss frozen).
Primary matching: both cuts scaled by one factor k (outage 0.5 k, lasting loss 0.05 k; bracket 0.1-8), matched on the TOTAL openings of the
fault-free follow-up to each competitor's count (duration rule, our three-day Leloux reading ``peers_leloux``, Ali peer index, 2021 method), accepted
within 0.8-1.25. Sensitivity: only the outage cut moved (d_big, bracket 0.06-3, lasting-loss cut 0.05). Recall = a NEW opening of an alarm of
EITHER type on the faulted unit inside the fault window (``simple_inject._score`` ``new_opening``), per fault type. Competitors at published settings,
scored the same way. Descriptive; no verdict.
A4 (PV): standing-alarm indicators of both alarm types at published cuts (0.5 / 0.05) on the fault-free fleets (follow-up) and on the SolarEdge case-study
plant (``case_core.real_fold``, history 60 days; local data, descriptive).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


si = _sib("simple_inject")
v6p = _sib("v6_pv")
tc = _sib("types_core")
r3c = _sib("review3_core")
HIST = si.HIST
D_BIG, D_SMALL = 0.5, 0.05
K_BRACKET = (0.1, 8.0)
OUT_BRACKET = (0.06, 3.0)
OK_BAND = (0.8, 1.25)
COMPETITORS = ("rule_xy", "peers_leloux", "ali_peer_index", "v2021")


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
    match: str
    kind: str
    new_opening: bool


class Matched(_S):
    fleet: str
    mode: str
    target: str
    target_count: int
    knob: float
    n_open: int
    ok: bool


class Result(ExperimentResult):
    faults: list[Fault]
    matched: list[Matched]
    n_clean_open: dict[str, int]
    a4: list[dict]


def both(Y: pd.DataFrame, ok: list[str], d_big: float = D_BIG, d_small: float = D_SMALL) -> pd.DataFrame:
    ep = unit_alarm_episodes(Y.iloc[:HIST], Y.iloc[HIST:], d_big=d_big, d_small=d_small, groups="string",
                             outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
    ep = ep[ep["unit"].isin(ok)]
    return ep.assign(rule=ep["type"], x_open=0.0)


def n_follow(ep: pd.DataFrame, X: pd.DataFrame) -> int:
    return int((ep["open"] >= X.index[HIST]).sum())


def competitor_episodes(Y: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"rule_xy": si._episodes_xy(Y), "peers_leloux": v6p._leloux_episodes(Y), "ali_peer_index": v6p._ali_episodes(Y),
            "v2021": v6p._v2021_episodes(Y)}  # fmt: skip


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    faults, matched, n_clean, a4 = [], [], {}, []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        counts = {m: v6p._count(ep, X, ok) for m, ep in competitor_episodes(X).items()}
        for m, n in counts.items():
            n_clean[f"{fleet}:{m}"] = int(n)
        n_clean[f"{fleet}:ours_published"] = n_follow(both(X, ok), X)
        knobs = {}
        for comp in COMPETITORS:
            for mode, mk, br in (
                ("k", lambda x: both(X, ok, D_BIG * x, D_SMALL * x), K_BRACKET),
                ("outcut", lambda x: both(X, ok, x, D_SMALL), OUT_BRACKET),
            ):
                x, n = tc.match_count(lambda v: n_follow(mk(v), X), counts[comp], br)
                knobs[(mode, comp)] = x
                matched.append(Matched(fleet=fleet, mode=mode, target=comp, target_count=counts[comp], knob=float(x), n_open=int(n),
                                       ok=bool(OK_BAND[0] * counts[comp] <= n <= OK_BAND[1] * counts[comp])))  # fmt: skip
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                idx, valid = Y.index, Y["Values"].notna()
                eps = {("ours_published", "k=1"): both(Y, ok)}
                for (mode, comp), x in knobs.items():
                    eps[(f"ours_{mode}", comp)] = (
                        both(Y, ok, D_BIG * x, D_SMALL * x) if mode == "k" else both(Y, ok, x, D_SMALL)
                    )
                eps |= {(c, "published"): e for c, e in competitor_episodes(Y).items()}
                for (method, match), e in eps.items():
                    for f in fl:
                        r = si._score(e, idx, f, valid[f[0]].to_numpy(), 1.0)
                        faults.append(Fault(fleet=fleet, seed=seed, method=method, match=match, kind=kind, new_opening=bool(r["new_opening"])))  # fmt: skip
        ep = both(X, ok)
        for t in ("outage", "persistent"):
            a4.append({"site": f"pvdaq_{fleet}", "kind": "pv_faultfree", "type": t, **r3c.standing(ep[ep["type"] == t], X.index[HIST:], ok)})  # fmt: skip
    case = _sib("case_core")
    fold, _ = case.real_fold(60)
    Xs = fold.X
    n_h = int((Xs.index < fold.hist_end).sum())
    units = [str(u) for u in Xs["Values"].columns]
    ep = unit_alarm_episodes(
        Xs.iloc[:n_h], Xs.iloc[n_h:], groups="string", outage_baseline="rolling", persistent_baseline="frozen"
    )
    ep = ep[ep["unit"].isin(units)]
    for t in ("outage", "persistent"):
        a4.append({"site": "solaredge_case", "kind": "case_study", "type": t, **r3c.standing(ep[ep["type"] == t], Xs.index[n_h:], units)})  # fmt: skip
    return Result(faults=faults, matched=matched, n_clean_open=n_clean, a4=a4)
