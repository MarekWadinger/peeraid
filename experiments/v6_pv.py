# type: ignore
"""v6 PV, injected faults only: PVDAQ 9069 and 7333, seeds 0-19, with the injectors of ``simple_inject``.

Pipeline: ``research/PIPELINE_V6.md``. Reuses ``simple_inject`` unchanged (loading, eligible units, injectors, fault
scoring, ``rule_xy`` episodes): history = the first 365 days, follow-up = the next 365 days, steps of 5-30 %, ramps of
90-365 days, 1-2-day outages. Methods at their published settings: the simple rule (pre-stated defaults), ``rule_xy``,
``peers_leloux`` and the Ali peer index (``competitors.ali_peer_scores`` / ``ali_peer_alarms``, 1 % day budget).
Operating point: D_small of the simple rule (D_big = 10 D_small) is found label-free by bisection so that its number of
openings on the fault-free fleet (follow-up, eligible units) equals the competitor's realised number there.
Real PV outage labels are not used. EXPLORATORY: both fleets were seen by earlier work.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.competitors import ali_peer_alarms, ali_peer_scores
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS
from anomalydetection.simple_rule import simple_rule_episodes

D_SMALL_BRACKET = (0.002, 0.5)
ITERS = 24
COMPETITORS = ("rule_xy", "peers_leloux", "ali_peer_index", "v2021")


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


si = _sibling("simple_inject")
sc = _sibling("simple_core")
v6 = _sibling("v6_core")
HIST = si.HIST


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    per_step: int = 2
    per_ramp: int = 2
    per_outage: int = 4
    d_small: float = 0.05
    d_big: float = 0.5
    window: int = 90
    n: int = 7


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
    delay: float | None


class Copy(_S):
    """One injected copy: follow-up episodes on eligible units and how many cover an injected fault (precision)."""

    fleet: str
    seed: int
    method: str
    kind: str
    n_episodes: int
    n_true: int


class Clean(_S):
    fleet: str
    method: str
    n_open: int
    unit_years: float
    knob: float | None
    target: int | None


class Result(ExperimentResult):
    n_units: dict[str, int]
    faults: list[Fault]
    copies: list[Copy]
    clean: list[Clean]


def _episodes_alarms(a: pd.DataFrame) -> pd.DataFrame:
    """Episodes (unit, open, close = first day off, rule, x_open) of a monitored-day alarm frame."""
    rows = []
    for u in a.columns:
        s = a[u].to_numpy(dtype=bool)
        d = np.diff(np.concatenate([[0], s.astype(int), [0]]))
        for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            rows.append((u, a.index[i], a.index[j] if j < len(a) else pd.NaT, "alarm", 0.0))
    return pd.DataFrame(rows, columns=["unit", "open", "close", "rule", "x_open"])


def _ali_episodes(X: pd.DataFrame) -> pd.DataFrame:
    y = X.xs("Values", level=0, axis=1).astype(float)
    cap = y.iloc[:HIST].quantile(0.995).where(lambda v: v > 0)
    score, ok = ali_peer_scores(y / cap, HIST, None, True)
    return _episodes_alarms(ali_peer_alarms(score, ok, HIST, alpha=0.01))


def _leloux_episodes(X: pd.DataFrame) -> pd.DataFrame:
    a = PEER_METHODS["peers_leloux"](X.iloc[:HIST], X.iloc[HIST:], threshold=None, groups="string", feature="Values")
    return _episodes_alarms(a)


def _v2021_episodes(X: pd.DataFrame) -> pd.DataFrame:
    v = X["Values"]
    return _episodes_alarms(v6.v2021_alarms(v, HIST, list(v.columns)))


def _simple_episodes(X: pd.DataFrame, cfg: Config, d_small: float | None = None) -> pd.DataFrame:
    kw = {"window": cfg.window, "d_big": cfg.d_big, "d_small": cfg.d_small, "n": cfg.n, "groups": "string"}
    if d_small is not None:
        kw |= {"d_small": d_small, "d_big": 10.0 * d_small}
    return simple_rule_episodes(X.iloc[:HIST], X.iloc[HIST:], **kw)


def _published(X: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    return {
        "simple_published": _simple_episodes(X, cfg),
        "rule_xy": si._episodes_xy(X),
        "peers_leloux": _leloux_episodes(X),
        "ali_peer_index": _ali_episodes(X),
        "v2021": _v2021_episodes(X),
    }


def _count(ep: pd.DataFrame, X: pd.DataFrame, ok: list[str]) -> int:
    return int(((ep["open"] >= X.index[HIST]) & ep["unit"].isin(ok)).sum())


def _match(count_of: Any, target: int) -> float:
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
    return min(cache.items(), key=lambda kv: (abs(kv[1] - target), kv[1]))[0]


def _lim(fault: tuple, n: int) -> int:
    _, kind, _, T, on, end = fault
    lim = end + si.GRACE if kind == "outage" else (on + T + si.RAMP_SLACK if kind == "ramp" else n - 1)
    return min(lim, n - 1)


def _covers(ep: pd.DataFrame, idx: pd.DatetimeIndex, faults: list[tuple], ok: list[str]) -> tuple[int, int]:
    """(episodes opened in the follow-up on eligible units, of which on a faulty unit within its fault window)."""
    e = ep[(ep["open"] >= idx[HIST]) & ep["unit"].isin(ok)]
    true = 0
    for u, o, c in zip(e["unit"], e["open"], e["close"], strict=True):
        for f in faults:
            if f[0] == u and o <= idx[_lim(f, len(idx))] and (pd.isna(c) or c > idx[f[4]]):
                true += 1
                break
    return len(e), true


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    s_star = 1.0  # not used: only recall by fault type
    faults: list[Fault] = []
    copies: list[Copy] = []
    clean: list[Clean] = []
    n_units: dict[str, int] = {}
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        n_units[fleet] = len(ok)
        uy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
        pub = _published(X, config)
        counts = {m: _count(ep, X, ok) for m, ep in pub.items()}
        for m, n in counts.items():
            clean.append(Clean(fleet=fleet, method=m, n_open=n, unit_years=uy, knob=None, target=None))
        knobs: dict[str, float] = {}
        for comp in COMPETITORS:
            x = _match(lambda d, X=X, ok=ok: _count(_simple_episodes(X, config, d), X, ok), counts[comp])
            knobs[f"simple_matched:{comp}"] = x
            n = _count(_simple_episodes(X, config, x), X, ok)
            clean.append(Clean(fleet=fleet, method=f"simple_matched:{comp}", n_open=n, unit_years=uy, knob=x,
                               target=counts[comp]))  # fmt: skip
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                valid = Y["Values"].notna()
                eps = _published(Y, config)
                for m, d in knobs.items():
                    eps[m] = _simple_episodes(Y, config, d)
                for m, ep in eps.items():
                    for f in fl:
                        r = si._score(ep, Y.index, f, valid[f[0]].to_numpy(), s_star)
                        faults.append(Fault(fleet=fleet, seed=seed, method=m, kind=kind, depth=f[2], duration=f[3],
                                            detected=r["detected"], delay=r["delay"]))  # fmt: skip
                    ne, nt = _covers(ep, Y.index, fl, ok)
                    copies.append(Copy(fleet=fleet, seed=seed, method=m, kind=kind, n_episodes=ne, n_true=nt))
    return Result(n_units=n_units, faults=faults, copies=copies, clean=clean)
