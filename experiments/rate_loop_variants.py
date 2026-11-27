"""Variants of the closed ticket-rate loop (latch, leak, deadband) on a daily cross-sectional robust z.

Loaded by ``jpv_core`` and ``jreal_core`` for the closed-loop baselines of the earlier benchmark (``v1_od7w``), which
the paper's false-alarm-ceiling figure shows. The code comes from the rate-control line; its runs, configs,
pre-registration, summary and notes were removed on 2026-11-03 and are in git history. E12 / E15 below name the fleet
harness and the daily z this code builds on.

Statistic (as E15 ``daily_z``): c = r - m_i (peer residual centred on the unit's history median), daily
cross-sectional robust z_t,i = (c_t,i - median_j c_t,j) / (1.4826 MAD_j c_t,j), alarm state when z < -k_t on n = 3
consecutive valid days (NaN days hold counter and state). A ticket is a maximal run of alarm days
(``tickets_from_alarms``), so an opening is a 0 -> 1 transition of the alarm state.

Controller (experiment-local; the basic loop is our own copy, not the exp/rate-control branch's code): an integrator
I on the charged openings C_t minus their budgeted number N_t r*, r* = B / (100 DAYS_PER_MONTH) per unit-day and
N_t = units with a defined z on day t (the exposure):

    I_{t+1} = clip((1 - leak) I_t + C_t - N_t r*, I_lo, I_hi),   k_{t+1} = k_0 + eta * shrink(I_{t+1}, D)

with k_0 = -Phi^-1(r*) (daily_z's default), eta = eta0 / M, M = B N / 100 the budgeted tickets per month (eta0 = the
rise of k after one month's worth of excess tickets), shrink(x, D) = sign(x) max(|x| - D, 0), and I_lo, I_hi the
values that put k at [k_min, k_max]. With leak = D = 0 this is ACI (Gibbs & Candes 2021) on the opening rate with
gamma = eta N: summing the update, sum_t (C_t - N_t r*) = I_{T+1} - I_1 - L + U, where L >= 0 / U >= 0 are the totals
removed by the lower / upper clip. Hence ``excess = sum C_t - r* sum N_t <= (k_max - k_0) / eta + U`` deterministically
(any dependence, any faults); L only lowers the realised rate. Every run stores I, L, U and checks the identity.

Variants (``ControllerSpec``):

- ``basic``: C_t = all openings.
- V1 ``latch``: an opened unit stays alarmed (one ticket) until its z rises above -k_rel on a valid day, and while
  latched it is excluded from the day's median / MAD (and cannot open again). Guarantee as basic (on all openings).
- V2 ``leak`` > 0 (forgetting) or ``deadband`` D > 0 (months of budget that move nothing): with D the bound gains
  + D M tickets; with leak the identity gains + leak sum_t I_t and there is NO long-run rate guarantee.
- V3 ``trim`` = kappa: an opening is charged only if its z on the opening day is >= -kappa k_t ("typical range");
  clear outliers pass uncharged. The bound then holds for the CHARGED (trimmed) openings only; the total rate is
  unbounded by construction (every clear outlier, true or false, is free).

Baselines per seed and budget: ``daily_z`` (budget default k_0), ``rule_xy`` (published, budget-free), conformal_peer
(E12 default); daily_z and rule_xy also at the label-free in-sample equal rate B (``peer.matched_threshold`` on the
faulty monitoring data, target = B on the observed exposure; favours them, not deployable).

Fleets: the E12 specs (``fleet_harness.FleetSpec``) with two optional extras: ``period`` (slice the loaded PVDAQ table,
P2 = 2107 2017-11..2023-12) and ``stress`` (synthetic masking stress: k simultaneous 30-day outages of fault-free units
plus one persistent 120-day 30 % loss starting 10 days later, both from the 90th monitored day; stored as episodes
of class ``stress_outage`` / ``stress_loss30``).
"""

import importlib.util
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter, model_validator

from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.episodes import DAYS_PER_MONTH, EPISODE_COLUMNS, tickets_from_alarms
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS, _residuals, matched_threshold, ticket_rate


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_e12 = _sibling("fleet_harness")
_b = _sibling("daily_z_baselines")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ControllerSpec(_Strict):
    latch: bool = False
    k_rel: PositiveFloat = 1.0
    leak: Annotated[float, Field(ge=0, lt=1)] = 0.0
    deadband: Annotated[float, Field(ge=0)] = 0.0
    """D in months of budgeted tickets (D M tickets)."""
    trim: PositiveFloat | None = None
    eta0: PositiveFloat = 1.0
    k_min: Annotated[float, Field(ge=0)] = 0.5
    k_max: PositiveFloat = 15.0
    n: PositiveInt = 3
    off_delay: PositiveInt = 1
    """m: an open ticket closes only after m consecutive valid clear days (z >= -k_t; latched: z > -k_rel)."""
    warm: bool = False
    """Start at the history cut: the smallest k whose fixed-k opening rate on the history is <= B (else k_0)."""


class Config(ExperimentConfig):
    fleet: dict[str, Any]
    groups: Literal["string", "fleet"]
    period: tuple[str, str] | None = None
    stress: list[Annotated[int, Field(ge=0)]] = [0]
    burn_in: PositiveInt = 60
    split_min_units: PositiveInt = 3
    budgets: Annotated[list[PositiveFloat], Field(min_length=1)] = [2.0, 5.0, 10.0]
    min_window: PositiveInt = 30
    controllers: dict[str, ControllerSpec]
    baselines: bool = True
    matched: bool = True
    match_to: list[str] = []
    """Also match daily_z and rule_xy (mode "equal_rate_ctrl:<name>") to each named controller's ticket rate per seed
    and B (label-free, in-sample)."""
    lag: Annotated[int, Field(ge=0)] = 2
    grace: Annotated[int, Field(ge=0)] = 2

    @model_validator(mode="after")
    def _check(self) -> "Config":
        spec = TypeAdapter(_e12.FleetSpec).validate_python(self.fleet)
        if spec.kind not in ("synthetic", "pvdaq"):
            raise ValueError("synthetic or pvdaq fleets only")
        if set(self.match_to) - set(self.controllers):
            raise ValueError("match_to must name a controller")
        if self.stress != [0] and spec.kind != "synthetic":
            raise ValueError("stress is synthetic only")
        return self


# ─── Controller ───────────────────────────────────────────────────────────────


def control(
    c: np.ndarray, budget: float, spec: ControllerSpec, k1: float | None = None, fixed: bool = False
) -> tuple[np.ndarray, dict[str, float]]:
    """Closed-loop alarms (time x unit bool) on the centred residual ``c`` (NaN = no data) and diagnostics.

    ``k1``: initial cut (default k_0); ``fixed``: hold k at k1 (no update; used for the warm start)."""
    T, N = c.shape
    r_star = budget / (100 * DAYS_PER_MONTH)
    k0 = _b.k_of(budget)
    M = budget * N / 100
    eta = spec.eta0 / M
    D = spec.deadband * M
    i_lo, i_hi = (spec.k_min - k0) / eta - D, (spec.k_max - k0) / eta + D
    k = k0 if k1 is None else min(max(k1, spec.k_min), spec.k_max)
    acc0 = (k - k0) / eta + (np.sign(k - k0) * D)
    acc, k_start = acc0, k
    lower = upper = leaked = 0.0
    cnt = np.zeros(N)
    clear = np.zeros(N)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    n_open = n_charged = exposure = 0.0
    k_hi, k_lo, k_sum, saturated = k, k, 0.0, 0
    for t in range(T):
        row = c[t]
        valid = ~np.isnan(row)
        ref = valid & ~alarm if spec.latch else valid
        z = np.full(N, np.nan)
        if ref.sum() >= 3:
            med = np.median(row[ref])
            mad = MAD_TO_SIGMA * np.median(np.abs(row[ref] - med))
            if mad > 0:
                z[valid] = (row[valid] - med) / mad
        zv = ~np.isnan(z)
        cond = zv & (z < -k)
        cnt = np.where(zv, np.where(cond, cnt + 1, 0), cnt)
        bad = zv & ((z <= -spec.k_rel) if spec.latch else cond)
        clear = np.where(alarm & zv, np.where(bad, 0, clear + 1), np.where(alarm, clear, 0))
        release = alarm & (clear >= spec.off_delay)
        opened = ~alarm & (cnt >= spec.n)
        alarm = (alarm & ~release) | opened
        clear[opened | release] = 0
        out[t] = alarm
        charged = opened & (z >= -spec.trim * k) if spec.trim is not None else opened
        n_t = float(zv.sum())
        e = float(charged.sum()) - n_t * r_star
        n_open += float(opened.sum())
        n_charged += float(charged.sum())
        exposure += n_t
        if fixed:
            continue
        leak_t = spec.leak * acc
        leaked += leak_t
        raw = acc - leak_t + e
        acc = min(max(raw, i_lo), i_hi)
        lower += acc - raw if raw < i_lo else 0.0
        upper += raw - acc if raw > i_hi else 0.0
        k = k0 + eta * float(np.sign(acc) * max(abs(acc) - D, 0.0))
        saturated += int(raw >= i_hi)
        k_hi, k_lo, k_sum = max(k_hi, k), min(k_lo, k), k_sum + k
    excess = n_charged - r_star * exposure
    identity = abs(excess - (acc - acc0 + leaked - lower + upper)) < 1e-6 * max(1.0, n_charged)
    diag = {
        "k0": k0, "k1": k_start, "k_final": k,
        "k_max_seen": k_hi, "k_min_seen": k_lo, "k_mean": k_sum / max(T, 1), "n_open": n_open,
        "n_charged": n_charged, "exposure_days": exposure, "excess_charged": excess,
        "bound": i_hi - acc0, "lower_clip": lower, "upper_clip": upper, "leaked": leaked,
        "identity_ok": float(identity), "saturated_days": float(saturated), "n_days": float(T),
    }  # fmt: skip
    return out, diag


def warm_k(c_hist: np.ndarray, budget: float, spec: ControllerSpec) -> float:
    """Smallest k in [k_min, k_max] whose fixed-k opening rate on the history is <= r* (bisection)."""
    r_star = budget / (100 * DAYS_PER_MONTH)

    def rate(k: float) -> float:
        _, d = control(c_hist, budget, spec, k1=k, fixed=True)
        return d["n_charged"] / max(d["exposure_days"], 1.0)

    lo, hi = spec.k_min, spec.k_max
    if rate(lo) <= r_star:
        return lo
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rate(mid) <= r_star else (mid, hi)
    return hi


def ratectl(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame,
    budget: float,
    spec: ControllerSpec,
    groups: Literal["string", "fleet"],
    feature: str = "Values",
    diags: list[dict[str, float]] | None = None,
) -> pd.DataFrame:
    """The controller on the monitored days (daily_z's centred residual, gate on)."""
    r_hist, r_mon = _residuals(X_history, X_monitor, feature, groups, True, True)
    k1 = warm_k(r_hist.to_numpy(dtype=float), budget, spec) if spec.warm else None
    out, diag = control(r_mon.to_numpy(dtype=float), budget, spec, k1=k1)
    if diags is not None:
        diags.append(diag)
    return pd.DataFrame(out, index=r_mon.index, columns=r_mon.columns)


def self_check() -> dict[str, bool]:
    """Toy checks: null fleet tracks B within the bound; latch makes one ticket per persistent fault."""
    rng = np.random.default_rng(0)
    T, N = 1500, 50
    c = rng.standard_t(4, size=(T, N)) * 0.05
    checks = {}
    for B in (2.0, 10.0):
        a, d = control(c, B, ControllerSpec())
        rate = 100 * DAYS_PER_MONTH * d["n_charged"] / d["exposure_days"]
        checks[f"null_identity_B{B:g}"] = bool(d["identity_ok"])
        checks[f"null_bound_B{B:g}"] = d["excess_charged"] <= d["bound"] + d["upper_clip"] + 1e-9
        checks[f"null_rate_near_B{B:g}"] = abs(rate - B) / B < 0.5
    c2 = c.copy()
    c2[300:900, 0] -= 1.0  # one persistent outage
    a, _ = control(c2, 5.0, ControllerSpec(latch=True))
    run = np.diff(np.concatenate([[0], a[:, 0].astype(int), [0]]))
    checks["latch_one_ticket"] = int((run[300:905] == 1).sum()) == 1 and bool(a[305:900, 0].all())
    c3 = c.copy()
    c3[300:900:2, 0] -= 1.0  # flickering fault: bad every other day
    a1, _ = control(c3, 5.0, ControllerSpec(n=1))
    a7, _ = control(c3, 5.0, ControllerSpec(n=1, off_delay=7))
    n1 = int((np.diff(np.concatenate([[0], a1[:, 0].astype(int)])) == 1)[300:900].sum())
    n7 = int((np.diff(np.concatenate([[0], a7[:, 0].astype(int)])) == 1)[300:900].sum())
    checks["off_delay_merges_flicker"] = n1 > 100 and n7 == 1
    k = warm_k(c[:200], 5.0, ControllerSpec())
    _, d = control(c[:200], 5.0, ControllerSpec(), k1=k, fixed=True)
    checks["warm_k_meets_budget"] = d["n_charged"] / d["exposure_days"] <= 5.0 / (100 * DAYS_PER_MONTH)
    _, d = control(c, 5.0, ControllerSpec(), k1=6.0)
    checks["warm_identity"] = bool(d["identity_ok"]) and d["k1"] == 6.0
    return checks


# ─── Fleet with optional period slice and masking stress ──────────────────────


class _Holder(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)
    fleet: Any
    lag: int
    grace: int


def _data(config: Config, holder: _Holder, seed: int, stress: int, cache: dict[str, Any]) -> Any:
    spec = holder.fleet
    if spec.kind == "pvdaq" and config.period is not None and "pvdaq" not in cache:
        from anomalydetection.datasets import load_pvdaq_2107, load_pvdaq_9069

        X = load_pvdaq_2107() if spec.system == "2107" else load_pvdaq_9069()
        cache["pvdaq"] = X.loc[(X.index >= config.period[0]) & (X.index <= config.period[1])]
    data = _e12._fleet(holder, seed, cache)
    if stress == 0:
        return data
    X = data.X.copy()
    v = X[data.feature]
    lost = data.lost_energy.copy()
    ep = data.labels["injected"]
    rng = np.random.default_rng(10_000 + seed)
    free = [u for u in v.columns if u not in set(ep["unit"])]
    units = list(rng.choice(free, size=stress + 1, replace=False))
    start = config.burn_in + 90
    rows = []
    for j, u in enumerate(units):
        cls, depth, a, length = ("stress_outage", 1.0, start, 30) if j < stress else ("stress_loss30", 0.3,
                                                                                       start + 10, 120)  # fmt: skip
        b = min(a + length, len(X)) - 1
        col = X.columns.get_loc((data.feature, u))
        before = X.iloc[a : b + 1, col].to_numpy(dtype=float)
        X.iloc[a : b + 1, col] = before * (1 - depth)
        lost.iloc[a : b + 1, lost.columns.get_loc(u)] += before * depth
        rows.append({"unit": u, "cls": cls, "depth": depth, "onset": X.index[a], "end": X.index[b]})
    extra = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype({"onset": X.index.dtype, "end": X.index.dtype})
    episodes = pd.concat([ep, extra]).sort_values(["onset", "unit"], ignore_index=True)
    return data.model_copy(update={"X": X, "lost_energy": lost, "labels": {"injected": episodes}})


# ─── Result ───────────────────────────────────────────────────────────────────


class EpisodeTable(_Strict):
    seed: list[int] = []
    stress: list[int] = []
    unit: list[str] = []
    cls: list[str] = []
    depth: list[float | None] = []
    onset: list[str] = []
    end: list[str] = []
    lost: list[float] = []


class SeedTable(_Strict):
    seed: list[int] = []
    stress: list[int] = []
    unit_months: list[float] = []
    months_exposure: list[list[float]] = []
    n_scored: list[int] = []
    ep_first: list[int] = []


class RunTable(_Strict):
    seed: list[int] = []
    stress: list[int] = []
    detector: list[str] = []
    mode: list[str] = []
    """"default" (label-free), "control" (closed loop), "equal_rate" (in-sample matched to B)."""
    budget: list[float | None] = []
    threshold: list[float | None] = []
    n_tickets: list[int] = []
    n_false: list[int] = []
    ewr: list[float | None] = []
    ttd: list[list[int | None]] = []
    tickets_by_month: list[list[int]] = []
    false_by_month: list[list[int]] = []
    diag: list[dict[str, float] | None] = []


class Result(ExperimentResult):
    fleet: str
    kind: str
    n_units: int
    months: list[str]
    self_checks: dict[str, bool]
    controllers: dict[str, dict[str, Any]]
    episodes: EpisodeTable
    seeds: SeedTable
    runs: RunTable


def _append(table: BaseModel, **values: Any) -> None:
    for key, value in values.items():
        getattr(table, key).append(value)


def run(config: Config) -> Result:
    checks = self_check()
    spec = TypeAdapter(_e12.FleetSpec).validate_python(config.fleet)
    holder = _Holder(fleet=spec, lag=config.lag, grace=config.grace)
    label = "silver" if spec.kind == "pvdaq" and spec.protocol == "silver" else "injected"
    cache: dict[str, Any] = {}
    out_ep, out_seed, out_run = EpisodeTable(), SeedTable(), RunTable()
    n_units, months_all = 0, None
    for stress in config.stress:
        for seed in config.seeds:
            data = _data(config, holder, seed, stress, cache)
            X, feature = data.X, data.feature
            n_units = X[feature].shape[1]
            entries = _e12._entries(X, config.burn_in, feature, "fleet", config.split_min_units)
            cohorts = _e12._cohorts(entries)
            if len(cohorts) != 1:
                raise RuntimeError("one common split expected")
            ctx = _e12._context(data, data.labels[label], entries, cohorts, holder)
            months, by_month = _e12._exposure(ctx)
            months_all = ctx.months
            _append(out_seed, seed=seed, stress=stress, unit_months=months, months_exposure=by_month,
                    n_scored=len(ctx.scored), ep_first=len(out_ep.seed))  # fmt: skip
            for row, lost in zip(ctx.scored.to_dict("records"), ctx.lost, strict=True):
                _append(out_ep, seed=seed, stress=stress, unit=str(row["unit"]), cls=str(row["cls"]),
                        depth=None if not np.isfinite(row["depth"]) else float(row["depth"]),
                        onset=_e12._date(row["onset"]), end=_e12._date(row["end"]), lost=lost)  # fmt: skip

            def record(name: str, mode: str, B: float | None, alarms: pd.DataFrame, thr: float | None,
                       diag: dict[str, float] | None = None, ctx: Any = ctx, seed: int = seed,
                       stress: int = stress) -> None:  # fmt: skip
                s = _e12._score(alarms, ctx, recall=True)
                opened = _e12._month(pd.Index(tickets_from_alarms(alarms)["open"]))
                _append(out_run, seed=seed, stress=stress, detector=name, mode=mode, budget=B, threshold=thr,
                        n_tickets=s["n_tickets"], n_false=s["n_false"], ewr=s["ewr"], ttd=s["ttd"],
                        tickets_by_month=[int((opened == m).sum()) for m in ctx.months],
                        false_by_month=s["n_false_by_month"], diag=diag)  # fmt: skip

            frame_months = float(X[feature].loc[X.index >= entries.min()].size) / DAYS_PER_MONTH
            ctrl_rate: dict[tuple[str, float], float] = {}
            for B in config.budgets:
                for name, cs in config.controllers.items():
                    diags: list[dict[str, float]] = []

                    def fn(h, m, B=B, cs=cs, diags=diags, feature=feature):
                        return ratectl(h, m, B, cs, config.groups, feature, diags)

                    alarms = _e12._combined(X, cohorts, fn)
                    record(name, "control", B, alarms, None, diags[0])
                    if name in config.match_to:
                        ctrl_rate[(name, B)] = ticket_rate(alarms)
            if not config.baselines:
                continue
            base = {"groups": config.groups, "feature": feature}
            rx = PEER_METHODS["rule_xy"]
            record("rule_xy", "default", None, _e12._combined(X, cohorts, _e12._fixed(rx, base, None)), None)
            for B in config.budgets:
                W = _e12._window(B, n_units, config.min_window)
                cp = {"smooth": 7, "low_energy_gate": True, **base, "budget": B, "window": W}
                record(
                    "conformal_peer",
                    "default",
                    B,
                    _e12._combined(X, cohorts, _e12._fixed(PEER_METHODS["conformal_peer"], cp, None)),
                    None,
                )
                dz = {**base, "budget": B}
                record("daily_z", "default", B, _e12._combined(X, cohorts, _e12._fixed(_b.daily_z, dz, None)),
                       _b.k_of(B))  # fmt: skip
                if not config.matched:
                    continue
                target = B * months / frame_months  # B on the observed exposure, in ticket_rate's units
                for name, fn0, p in (("daily_z", _b.daily_z, dz), ("rule_xy", rx, base)):
                    st = _e12._staggered(fn0, p, X, cohorts)
                    thr = float(matched_threshold(st, X, None, budget=target))
                    alarms = st(X, None, threshold=thr)
                    record(name, "equal_rate", B, alarms, thr)
                    for ctrl in config.match_to:
                        if ctrl_rate.get((ctrl, B), 0.0) > 0:
                            thr = float(matched_threshold(st, X, None, budget=ctrl_rate[(ctrl, B)]))
                            record(name, f"equal_rate_ctrl:{ctrl}", B, st(X, None, threshold=thr), thr)
    return Result(
        fleet=spec.name, kind=spec.kind, n_units=n_units, months=list(months_all or []), self_checks=checks,
        controllers={k: v.model_dump() for k, v in config.controllers.items()}, episodes=out_ep, seeds=out_seed,
        runs=out_run,
    )  # fmt: skip
