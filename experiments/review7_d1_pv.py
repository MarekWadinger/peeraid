# type: ignore
# ruff: noqa: E501, B023, E731
"""D1 (PV) of ``review7_prestatement.md``: PVDAQ 9069, masked outage (step repaired after L = 40 days, as B1 of ``review4_pv``), 20 seeds.

Budgets B in {0.056, 0.64} false openings per string-year (all openings of the design on the fault-free follow-up). Step 1: alert cut
d_small (log bisection 0.002-0.5) so that the alert alone raises B/2; step 2: with it fixed, outage cut d_big (0.06-3.0) so that the
design's total reaches B (accepted within 0.8-1.25 of the rounded target, else ``ok`` False). Designs: separate, combined, reflash.
Credit: a NEW opening of the unit in [outage onset, onset + 3 d]. Also stored: the outage began under an open alarm of the unit.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import simple_rule_episodes

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r4 = _load("review4_pv")
dp = r4.dp
si, tc = dp.si, dp.tc
HIST = si.HIST
OK_BAND = (0.8, 1.25)
LENGTH = 40


class Config(ExperimentConfig):
    fleets: list[str] = ["9069"]
    budgets: list[float] = [0.056, 0.64]
    per_depth: int = 2


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Hit(_S):
    seed: int
    budget: float
    design: str
    depth: float
    duration: int
    hit: bool
    under_open: bool


class Cut(_S):
    budget: float
    design: str
    d_small: float
    d_big: float
    target: int
    realised: int
    alert_target: int
    alert_realised: int
    ok: bool


class Result(ExperimentResult):
    string_years: float
    n_eligible: int
    cuts: list[Cut]
    hits: list[Hit]


def _uae(Y, ok, db, ds):
    ep = unit_alarm_episodes(Y.iloc[:HIST], Y.iloc[HIST:], d_big=db, d_small=ds, groups="string",
                             outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
    return dp._norm(ep[ep["unit"].isin(ok)])


def alert_eps(Y, ok, db, ds):
    e = _uae(Y, ok, 3.0, ds)
    return e[e["type"] == "persistent"]


def sep_eps(Y, ok, db, ds):
    return _uae(Y, ok, db, ds)


def comb_eps(Y, ok, db, ds):
    ep = simple_rule_episodes(Y.iloc[:HIST], Y.iloc[HIST:], groups="string", d_big=db, d_small=ds)
    return dp._norm(ep[ep["unit"].isin(ok)], "single")


def reflash_eps(Y, ok, db, ds):
    comb = comb_eps(Y, ok, db, ds)
    out = _uae(Y, ok, db, ds)
    out = out[out["type"] == "outage"]
    have = set(zip(comb["unit"], comb["open"], strict=True))
    rows = []
    for u, o in zip(out["unit"], out["open"], strict=True):
        if (u, o) in have:
            continue
        e = comb[comb["unit"] == u]
        if ((e["open"] <= o) & (e["close"].isna() | (e["close"] > o))).any():
            rows.append((u, o, pd.NaT, "reflash"))
    extra = pd.DataFrame(rows, columns=["unit", "open", "close", "type"])
    return pd.concat([comb, extra], ignore_index=True).sort_values(["unit", "open"], ignore_index=True)


DESIGNS = {"separate": sep_eps, "combined": comb_eps, "reflash": reflash_eps}


def run(config: Config) -> Result:
    fleet = config.fleets[0]
    X = si._load(fleet)
    ok = si._eligible(X)
    sy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
    nf = lambda ep: dp.n_follow(ep, X, ok)  # noqa: E731
    cuts, plan = [], {}
    for B in config.budgets:
        T, Ta = int(round(B * sy)), int(round(B / 2 * sy))
        ds, na = tc.match_count(lambda x: nf(alert_eps(X, ok, 3.0, x)), Ta, (0.002, 0.5))
        for name, fn in DESIGNS.items():
            x, n = tc.match_count(lambda xx: nf(fn(X, ok, xx, ds)), T, (max(0.06, 1.001 * ds), 3.0))
            plan[(B, name)] = (x, ds)
            cuts.append(Cut(budget=B, design=name, d_small=float(ds), d_big=float(x), target=T, realised=int(n), alert_target=Ta,
                            alert_realised=int(na), ok=bool(OK_BAND[0] * T <= n <= OK_BAND[1] * T)))  # fmt: skip
    hits: list[Hit] = []
    for seed in config.seeds:
        Y, fl = r4.inject(X, np.random.default_rng([seed, LENGTH]), ok, config.per_depth, LENGTH)
        idx = Y.index
        for (B, name), (x, ds) in plan.items():
            ep = DESIGNS[name](Y, ok, x, ds)
            for u, depth, T, _delta, on in fl:
                day = idx[on]
                hits.append(Hit(seed=seed, budget=B, design=name, depth=float(depth), duration=int(T),
                                hit=len(dp._opens(ep, u, day, day + dp.OUT_WINDOW)) > 0, under_open=dp._under_open(ep, u, day)))  # fmt: skip
    return Result(string_years=sy, n_eligible=len(ok), cuts=cuts, hits=hits)
