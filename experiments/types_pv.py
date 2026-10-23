# type: ignore
"""Decoupled alarm types on injected PV faults (``research/ALARM_TYPES.md``): PVDAQ 9069 and 7333, seeds 0-19.

Same injectors, eligible units, windows and scoring as ``v6_pv`` (``simple_inject``): per seed three fleet copies with
steps (5-30 %), ramps (90-365 days) and 1-2-day outages; history = first 365 days, follow-up = next 365. Evidence per
type: outage type on the injected outages, persistent type on the steps, slow loss (monthly report line, not an alarm)
on the ramps (delay = days from onset to the first flagged month end; found within the ramp plus 14 days). Clean-fleet
counts: unit alarms per unit-year of each type, report lines per unit-year, and the unit alarms the fleet-wide rule
folds into group events. Competitors are NOT rerun: read the stored ``v6_pv`` run (same seeds and injections; checked in
``types_summarise.py``). EXPLORATORY: both fleets were seen before; thresholds are ours.
"""

from functools import partial

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import fleet_wide_events, slow_loss_reports
from anomalydetection.alarm_types import unit_alarm_episodes as _unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


si = _sibling("simple_inject")
v6p = _sibling("v6_pv")
tc = _sibling("types_core")
HIST = si.HIST
COMPETITORS = ("rule_xy", "peers_leloux", "ali_peer_index", "v2021")
D_BIG_BRACKET = (0.06, 1.5)
D_SMALL_BRACKET = (0.002, 0.5)
TYPE_OF = {"outage": "outage", "step": "persistent", "ramp": "slow"}


BASELINE = "frozen"
"""Set by ``run`` from ``Config.baseline``: A = "frozen", C = "rolling" (``baseline_fix_prestatement.md``)."""


def _uae(*a, **k):
    return _unit_alarm_episodes(*a, baseline=BASELINE, **k)


class Config(ExperimentConfig):
    baseline: str = "frozen"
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
    type: str
    depth: float
    duration: int
    detected: bool
    delay: float | None


class Copy(_S):
    """Follow-up alarms (or report lines) of the type on eligible units, and how many cover an injected fault."""

    fleet: str
    seed: int
    method: str
    kind: str
    type: str
    n_alarms: int
    n_true: int


class Matched(_S):
    """Label-free match of our knob to a competitor's opening count on the fault-free fleet (follow-up)."""

    fleet: str
    competitor: str
    type: str
    knob: float
    target: int
    n_open: int


class Clean(_S):
    fleet: str
    unit_years: float
    n_units: int
    n_outage: int
    n_persistent: int
    n_report_lines: int
    n_events: int
    n_folded: int
    event_sizes: list[int]


class Result(ExperimentResult):
    faults: list[Fault]
    copies: list[Copy]
    clean: list[Clean]
    matched: list[Matched]


def _episodes(Y: pd.DataFrame, kind_type: str, ok: list[str], knob: float | None = None) -> pd.DataFrame:
    kw = {}
    if knob is not None:  # matched: outage varies d_big; persistent varies d_small with d_big = 10 d_small (as v6_pv)
        kw = {"d_big": knob} if kind_type == "outage" else {"d_small": knob, "d_big": 10.0 * knob}
    ep = _uae(Y.iloc[:HIST], Y.iloc[HIST:], groups="string", **kw)
    ep = ep[ep["type"] == kind_type].assign(rule=kind_type, x_open=0.0)
    return ep[ep["unit"].isin(ok)]


def _n_open(X: pd.DataFrame, typ: str, ok: list[str], knob: float) -> int:
    """Openings of the type in the follow-up of the (fault-free) fleet X at the knob."""
    return int((_episodes(X, typ, ok, knob)["open"] >= X.index[HIST]).sum())


def _reports(Y: pd.DataFrame, ok: list[str]) -> pd.DataFrame:
    r = slow_loss_reports(Y.iloc[:HIST], Y.iloc[HIST:], groups="string")
    return r[r["unit"].isin(ok) & r["report"]]


def _slow_hit(rep: pd.DataFrame, idx: pd.DatetimeIndex, fault: tuple) -> float | None:
    """Days from onset to the first flagged month end of the unit inside [onset, onset + T + RAMP_SLACK]."""
    u, _, _, T, on, _ = fault
    lim = idx[min(on + T + si.RAMP_SLACK, len(idx) - 1)]
    m = rep.loc[(rep["unit"] == u) & (rep["month_end"] >= idx[on]) & (rep["month_end"] <= lim), "month_end"]
    return float((m.min() - idx[on]).days) if len(m) else None


def _slow_true(rep: pd.DataFrame, idx: pd.DatetimeIndex, faults: list[tuple]) -> int:
    n = 0
    for u, me in zip(rep["unit"], rep["month_end"], strict=True):
        n += any(f[0] == u and idx[f[4]] <= me <= idx[min(f[4] + f[3] + si.RAMP_SLACK, len(idx) - 1)] for f in faults)
    return n


def run(config: Config) -> Result:
    global BASELINE
    BASELINE = config.baseline
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    faults, copies, clean, matched = [], [], [], []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        uy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
        ep = _uae(X.iloc[:HIST], X.iloc[HIST:], groups="string")
        mon = ep[(ep["open"] >= X.index[HIST]) & ep["unit"].isin(ok)]
        events, folded = fleet_wide_events(mon, ok, groups="string")
        clean.append(Clean(fleet=fleet, unit_years=uy, n_units=len(ok), n_outage=int((mon["type"] == "outage").sum()),
                           n_persistent=int((mon["type"] == "persistent").sum()), n_report_lines=len(_reports(X, ok)),
                           n_events=len(events), n_folded=len(folded),
                           event_sizes=[int(v) for v in events["n_unit_alarms"]]))  # fmt: skip
        counts = {m: v6p._count(ep_, X, ok) for m, ep_ in v6p._published(X, v6p.Config()).items() if m in COMPETITORS}
        knobs: dict[tuple[str, str], float] = {}
        for typ, bracket in (("outage", D_BIG_BRACKET), ("persistent", D_SMALL_BRACKET)):
            for comp in COMPETITORS:
                x, n = tc.match_count(partial(_n_open, X, typ, ok), counts[comp], bracket)
                knobs[(typ, comp)] = x
                matched.append(Matched(fleet=fleet, competitor=comp, type=typ, knob=x, target=counts[comp], n_open=n))
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                idx = Y.index
                typ = TYPE_OF[kind]
                if typ == "slow":
                    rep = _reports(Y, ok)
                    for f in fl:
                        d = _slow_hit(rep, idx, f)
                        faults.append(Fault(fleet=fleet, seed=seed, method="ours", kind=kind, type=typ, depth=f[2],
                                            duration=f[3], detected=d is not None, delay=d))  # fmt: skip
                    copies.append(Copy(fleet=fleet, seed=seed, method="ours", kind=kind, type=typ, n_alarms=len(rep),
                                       n_true=_slow_true(rep, idx, fl)))  # fmt: skip
                    pe = _episodes(Y, "persistent", ok)
                    for f in fl:  # extra for baseline_fix: persistent type on the same ramps
                        r = si._score(pe, idx, f, Y["Values"].notna()[f[0]].to_numpy(), 1.0)
                        faults.append(Fault(fleet=fleet, seed=seed, method="ours_persistent", kind=kind,
                                            type="persistent", depth=f[2], duration=f[3],
                                            detected=r["detected"], delay=r["delay"]))  # fmt: skip
                    continue
                valid = Y["Values"].notna()
                for method, knob in (("ours", None), *((f"matched:{c}", knobs[(typ, c)]) for c in COMPETITORS)):
                    e = _episodes(Y, typ, ok, knob)
                    for f in fl:
                        r = si._score(e, idx, f, valid[f[0]].to_numpy(), 1.0)
                        faults.append(Fault(fleet=fleet, seed=seed, method=method, kind=kind, type=typ, depth=f[2],
                                            duration=f[3], detected=r["detected"], delay=r["delay"]))  # fmt: skip
                    ne, nt = v6p._covers(e, idx, fl, ok)
                    copies.append(Copy(fleet=fleet, seed=seed, method=method, kind=kind, type=typ, n_alarms=ne,
                                       n_true=nt))  # fmt: skip
    return Result(faults=faults, copies=copies, clean=clean, matched=matched)
