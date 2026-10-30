# type: ignore
# ruff: noqa: E501, B023, E731
"""E1 of ``decoupling_prestatement.md``: an outage on a PV unit that already has a lasting loss (masked case).

Fault-free PVDAQ 9069 and 7333 (history 365 d, follow-up 365 d, eligible units, as ``simple_inject``), seeds 0-19. Per seed
three fleet copies on distinct random units: MASKED (a step of 5 / 10 / 20 / 30 % loss, 2 each, from t0 in the first 30
follow-up days, persisting; on the same unit an outage of 1 or 2 days with yield 0 at t0 + delta, delta uniform 10-60 d),
STEP only and OUTAGE only (``simple_inject._inject``, the generators of the manuscript). Strict credit: a fault counts only by
a NEW opening on its unit (masked outage: in [onset, onset + 3 d]; masked step: in [t0, outage onset - 1 d]; step-only: in
[t0, end of follow-up]; outage-only: in [onset, onset + 3 d] and, as the manuscript, in [onset, end + 2 d]).

Methods: ours decoupled (outage type on the rolling baseline + lasting-loss type on the frozen one, ``unit_alarm_episodes``),
ours combined (``simple_rule_episodes``, one alarm), duration rule (``rule_xy``, published x = 0.2), Leloux per-test 1 d
(``peers_leloux`` with n = 1, k = 3), Ali peer index (``ali_peer_alarms``). Competitors stay at their published settings.
Matching (label-free, on the fault-free fleet's follow-up, all openings of the method): our two cuts are scaled by one factor
k (outage 0.5 k, lasting loss 0.05 k) by log bisection to a target count, accepted within 0.8-1.25 times the target.
Targets: ``dec`` = decoupled at k = 1 (for the decoupled-against-combined pair), and each competitor's published count.
Variant ``reflash`` (added after the pre-statement, before any result): the combined alarm plus reflash notifications, counted as openings.
Sensitivity ``dec_outcut``: combined with only the outage cut moved (d_small 0.05) to the ``dec`` target.
EXPLORATORY in the sense of ``decoupling_prestatement.md``; no setting is tuned after seeing results.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import peers_leloux
from anomalydetection.simple_rule import simple_rule_episodes

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


si = _load("simple_inject")
v6p = _load("v6_pv")
tc = _load("types_core")
HIST = si.HIST
D_BIG, D_SMALL = 0.5, 0.05
K_BRACKET = (0.1, 8.0)
D_BIG_BRACKET = (0.06, 3.0)
OK_BAND = (0.8, 1.25)
OUT_WINDOW = pd.Timedelta(days=3)
COMPETITORS = ("dur", "lel1", "ali")
STEP_DEPTHS = si.STEP_DEPTHS
DELTA = (10, 60)


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    per_depth: int = 2


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fault(_S):
    fleet: str
    seed: int
    method: str
    match: str
    arm: str
    kind: str
    depth: float
    duration: int
    delta: int
    hit: bool
    hit_manuscript: bool
    hit_outage_type: bool
    under_open: bool


class Matched(_S):
    fleet: str
    method: str
    target: str
    target_count: int
    knob: float
    n_open: int
    ok: bool


class Result(ExperimentResult):
    faults: list[Fault]
    matched: list[Matched]
    n_clean_open: dict[str, int]
    n_eligible: dict[str, int]


def _norm(ep: pd.DataFrame, typ: str | None = None) -> pd.DataFrame:
    ep = ep.copy()
    if "type" not in ep.columns:
        ep["type"] = typ or "single"
    return ep[["unit", "open", "close", "type"]]


def dec_episodes(Y: pd.DataFrame, ok: list[str], k: float = 1.0) -> pd.DataFrame:
    ep = unit_alarm_episodes(Y.iloc[:HIST], Y.iloc[HIST:], d_big=D_BIG * k, d_small=D_SMALL * k, groups="string",
                             outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
    return _norm(ep[ep["unit"].isin(ok)])


def comb_episodes(Y: pd.DataFrame, ok: list[str], k: float = 1.0, outage_cut_only: bool = False) -> pd.DataFrame:
    kw = {"d_big": k} if outage_cut_only else {"d_big": D_BIG * k, "d_small": D_SMALL * k}
    ep = simple_rule_episodes(Y.iloc[:HIST], Y.iloc[HIST:], groups="string", **kw)
    return _norm(ep[ep["unit"].isin(ok)], "single")


def reflash_episodes(Y: pd.DataFrame, ok: list[str], k: float = 1.0) -> pd.DataFrame:
    """Combined single alarm plus REFLASH notifications (added after the pre-statement, prior-art remedy ISA-18.2 / EEMUA 191):
    when a unit's combined alarm is already open and its rolling-baseline outage condition (x_roll < -0.5 k) starts on a valid day,
    a new notification is raised (an extra opening, type ``reflash``) without closing the open alarm."""
    comb = comb_episodes(Y, ok, k)
    out = unit_alarm_episodes(Y.iloc[:HIST], Y.iloc[HIST:], d_big=D_BIG * k, d_small=D_SMALL * k, groups="string",
                              outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
    out = out[(out["type"] == "outage") & out["unit"].isin(ok)]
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


def dur_episodes(Y: pd.DataFrame, ok: list[str]) -> pd.DataFrame:
    return _norm(si._episodes_xy(Y), "single")


def lel1_episodes(Y: pd.DataFrame, ok: list[str]) -> pd.DataFrame:
    a = peers_leloux(Y.iloc[:HIST], Y.iloc[HIST:], threshold=None, n=1, groups="string", feature="Values")
    return _norm(v6p._episodes_alarms(a), "single")


def ali_episodes(Y: pd.DataFrame, ok: list[str]) -> pd.DataFrame:
    return _norm(v6p._ali_episodes(Y), "single")


def n_follow(ep: pd.DataFrame, X: pd.DataFrame, ok: list[str]) -> int:
    return int(((ep["open"] >= X.index[HIST]) & ep["unit"].isin(ok)).sum())


def _inject_masked(X, rng, ok, per_depth):
    """Steps (depth x per_depth units) with an outage of 1 or 2 days on the same unit, delta days after the step onset."""
    spec = [(d, 1 + r) for d in STEP_DEPTHS for r in range(per_depth)]
    units = rng.choice(ok, size=len(spec), replace=False)
    Y = X.copy()
    n = len(X)
    faults = []
    for u, (depth, T) in zip(units, spec, strict=True):
        t0 = HIST + int(rng.integers(0, 30))
        delta = int(rng.integers(DELTA[0], DELTA[1] + 1))
        on = t0 + delta
        f = np.ones(n)
        f[t0:] = 1 - depth
        f[on : on + T] = 0.0
        Y[("Values", str(u))] = Y[("Values", str(u))] * f
        faults.append((str(u), depth, T, t0, delta, on))
    return Y, faults


def _opens(ep: pd.DataFrame, unit: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    e = ep[ep["unit"] == unit]
    return e[(e["open"] >= lo) & (e["open"] <= hi)]


def _under_open(ep: pd.DataFrame, unit: str, day: pd.Timestamp) -> bool:
    e = ep[ep["unit"] == unit]
    prev = day - pd.Timedelta(days=1)
    return bool(((e["open"] <= prev) & (e["close"].isna() | (e["close"] >= day))).any())


def _rec(fleet, seed, method, match, copy, kind, depth, duration, delta, ep, unit, lo, hi, onset, hi_ms) -> Fault:
    h = _opens(ep, unit, lo, hi)
    return Fault(fleet=fleet, seed=seed, method=method, match=match, arm=copy, kind=kind, depth=float(depth),
                 duration=int(duration), delta=int(delta), hit=len(h) > 0,
                 hit_manuscript=len(_opens(ep, unit, lo, hi_ms)) > 0,
                 hit_outage_type=bool((h["type"] == "outage").any()), under_open=_under_open(ep, unit, onset))  # fmt: skip


def score_copy(fleet, seed, method, match, copy, ep, idx, fl) -> list[Fault]:
    out = []
    if copy == "masked":
        for u, depth, T, t0, delta, on in fl:
            day = idx[on]
            out.append(_rec(fleet, seed, method, match, copy, "masked_outage", depth, T, delta, ep, u, day,
                            day + OUT_WINDOW, day, day + pd.Timedelta(days=T - 1 + si.GRACE)))  # fmt: skip
            out.append(_rec(fleet, seed, method, match, copy, "masked_step", depth, T, delta, ep, u, idx[t0],
                            day - pd.Timedelta(days=1), idx[t0], day - pd.Timedelta(days=1)))  # fmt: skip
    elif copy == "step":
        for u, _, depth, _, on, _ in fl:
            out.append(_rec(fleet, seed, method, match, copy, "step", depth, 0, 0, ep, u, idx[on], idx[-1], idx[on], idx[-1]))  # fmt: skip
    else:
        for u, _, depth, T, on, end in fl:
            day = idx[on]
            out.append(_rec(fleet, seed, method, match, copy, "outage", depth, T, 0, ep, u, day, day + OUT_WINDOW, day,
                            idx[min(end + si.GRACE, len(idx) - 1)]))  # fmt: skip
    return out


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_depth, per_ramp=1, per_outage=4)
    faults: list[Fault] = []
    matched: list[Matched] = []
    n_clean: dict[str, int] = {}
    n_elig: dict[str, int] = {}
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        n_elig[fleet] = len(ok)
        comp_fn = {"dur": dur_episodes, "lel1": lel1_episodes, "ali": ali_episodes}
        counts = {c: n_follow(f(X, ok), X, ok) for c, f in comp_fn.items()}
        counts["dec"] = n_follow(dec_episodes(X, ok, 1.0), X, ok)
        counts["comb_pub"] = n_follow(comb_episodes(X, ok, 1.0), X, ok)
        counts["reflash_pub"] = n_follow(reflash_episodes(X, ok, 1.0), X, ok)
        n_clean |= {f"{fleet}:{m}": n for m, n in counts.items()}

        # knobs: decoupled and combined scaled to each target; combined outage-cut-only to the 'dec' target
        knobs: dict[tuple[str, str], float] = {("dec", "published"): 1.0, ("comb", "published"): 1.0}
        plan = [("dec", t) for t in COMPETITORS] + [("comb", t) for t in ("dec", *COMPETITORS)]
        plan += [("reflash", t) for t in ("dec", *COMPETITORS)]
        knobs[("reflash", "published")] = 1.0
        for method, target in plan:
            make = {"dec": dec_episodes, "comb": comb_episodes, "reflash": reflash_episodes}[method]
            x, n = tc.match_count(lambda k: n_follow(make(X, ok, k), X, ok), counts[target], K_BRACKET)
            knobs[(method, target)] = x
            matched.append(Matched(fleet=fleet, method=method, target=target, target_count=counts[target], knob=x,
                                   n_open=n, ok=bool(OK_BAND[0] * counts[target] <= n <= OK_BAND[1] * counts[target])))  # fmt: skip
        x, n = tc.match_count(lambda k: n_follow(comb_episodes(X, ok, k, True), X, ok), counts["dec"], D_BIG_BRACKET)
        knobs[("comb", "dec_outcut")] = x
        matched.append(Matched(fleet=fleet, method="comb_outcut", target="dec", target_count=counts["dec"], knob=x,
                               n_open=n, ok=bool(OK_BAND[0] * counts["dec"] <= n <= OK_BAND[1] * counts["dec"])))  # fmt: skip

        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            copies = {}
            Ym, flm = _inject_masked(X, rng, ok, config.per_depth)
            copies["masked"] = (Ym, flm)
            copies["step"] = si._inject(X, "step", rng, ok, icfg)
            copies["outage"] = si._inject(X, "outage", rng, ok, icfg)
            for copy, (Y, fl) in copies.items():
                idx = Y.index
                eps = {
                    ("dec", "published"): dec_episodes(Y, ok, 1.0),
                    ("comb", "published"): comb_episodes(Y, ok, 1.0),
                    ("reflash", "published"): reflash_episodes(Y, ok, 1.0),
                }
                for (method, target), k in knobs.items():
                    if target == "published":
                        continue
                    if method == "dec":
                        eps[(method, target)] = dec_episodes(Y, ok, k)
                    elif method == "reflash":
                        eps[(method, target)] = reflash_episodes(Y, ok, k)
                    elif target == "dec_outcut":
                        eps[("comb_outcut", "dec")] = comb_episodes(Y, ok, k, True)
                    else:
                        eps[(method, target)] = comb_episodes(Y, ok, k)
                eps |= {(c, "published"): f(Y, ok) for c, f in comp_fn.items()}
                for (method, target), ep in eps.items():
                    faults += score_copy(fleet, seed, method, target, copy, ep, idx, fl)
    return Result(faults=faults, matched=matched, n_clean_open=n_clean, n_eligible=n_elig)
