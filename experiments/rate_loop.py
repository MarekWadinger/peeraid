"""Closed-loop control of a fleet's total ticket-opening rate (an earlier design of ours; shared code, no TOML).

Loaded by ``jreal_core`` for the closed-loop baselines of the earlier benchmark (``raw_basic``), which the paper's
false-alarm-ceiling figure shows. The code comes from the rate-control line; its runs, configs, pre-registration,
summary and notes were removed on 2026-11-03 and are in git history. E12 / E15 below name the fleet harness
(``fleet_harness``) and the daily z (``daily_z_baselines``) this code builds on.

Detector ``ratectl``: E15 ``daily_z``'s statistic (daily cross-sectional robust z of the centred peer residual,
n = 3 valid-day on-delay, NaN days hold) with ONE fleet-wide cut k_t adapted online by an integral (ACI / Robbins-Monro)
update on the realised ticket openings:

    k_{t+1} = max(k_min, k_t + eta * (O_t - r* N_t)),   r* = B / (100 DAYS_PER_MONTH),   eta = g / (r* N D)

- O_t = tickets opened on day t (rising edges of the alarm state = the openings ``tickets_from_alarms`` counts),
  N_t = units observed on day t (the exposure), N = fleet size, D = DAYS_PER_MONTH. g = the rise of k caused by one
  month's worth of target tickets in excess ("gain"; dimensionless).
- Openings are blocked while k_t >= k_max (the alarm condition can still build up; existing tickets stay open). So
  k_t <= k_max + eta N for all t, and k_t >= k_min.
- ``robust`` (variant): openings of units whose z on the opening day is below -kappa_s ("strong evidence") are not
  fed back (they are still tickets). The bound then covers only the weak-evidence openings.

Guarantee (deterministic, any data): for every window of days [s, t],
    sum_{u=s}^{t} (O_u - r* N_u) <= (k_{t+1} - k_s) / eta <= (k_max - k_min) / eta + N,
because max(k_min, x) >= x telescopes. Dividing by the window's unit-days gives the excess rate.

Fleets, split, masking, injection, scoring: the fleet harness (``experiments/fleet_harness.py``). Experiment-local
extension: ``outage_units`` > 0 adds m simultaneous outages (depth ``outage_depth`` for ``outage_days`` days on m units
without an injected episode, common onset drawn in the monitored period) as extra labelled episodes ("outage" class) to
probe masking. Baselines at label-free defaults (conformal_peer, rule_xy, daily_z, quota_paced) and, label-free
in-sample, at equal realised TOTAL ticket rate to the controller (knob bisected on the faulty monitoring data; favours
the baselines).
"""

import importlib.util
import math
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

from anomalydetection.datasets import load_pvdaq_2107, load_pvdaq_9069
from anomalydetection.episodes import EPISODE_COLUMNS, tickets_from_alarms
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import _residuals, conformal_peer, rule_xy
from anomalydetection.ratecontrol import rate_control


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_e12 = _sibling("fleet_harness")
_e15 = _sibling("daily_z_baselines")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Controller(_Strict):
    gain: PositiveFloat = 0.5
    k_min: float = 2.0
    k_max: float = 8.0
    robust: PositiveFloat | None = None
    """kappa_s: openings with z < -kappa_s are not fed back (None = all openings count)."""


Baseline = Literal["daily_z", "rule_xy", "conformal_peer", "quota_paced"]


class Config(ExperimentConfig):
    fleet: Annotated[_e12.SyntheticFleet | _e12.PvdaqFleet, Field(discriminator="kind")]
    groups: Literal["string", "fleet"]
    period: tuple[str, str] | None = None
    split_min_units: PositiveInt = 3
    burn_in: PositiveInt = 60
    budgets: Annotated[list[PositiveFloat], Field(min_length=1)] = [2.0, 5.0, 10.0]
    min_window: PositiveInt = 30
    controllers: dict[str, Controller]
    primary: str
    """Controller whose realised total rate the baselines are matched to."""
    baselines: list[Baseline] = ["daily_z", "rule_xy", "conformal_peer", "quota_paced"]
    matched: list[Baseline] = ["daily_z", "rule_xy", "conformal_peer"]
    outage_units: NonNegativeInt = 0
    outage_days: PositiveInt = 14
    outage_depth: Annotated[float, Field(gt=0, le=1)] = 0.9
    lag: Annotated[int, Field(ge=0)] = 2
    grace: Annotated[int, Field(ge=0)] = 2


class Row(_Strict):
    seed: int
    budget: float
    method: str
    mode: Literal["default", "matched", "ctl"]
    knob: float | None
    n_tickets: int
    n_false: int
    unit_months: float
    total_rate: float
    ft_rate: float
    worst_month_total: float
    """max over months (exposure >= half the median month) of the month's total tickets per 100 unit-months."""
    worst_month_false: float
    ewr: float | None
    n_scored: int
    n_detected: int
    ttd_median: float | None
    ttd_p90: float | None
    n_ttd_le_7: int
    n_regular: int
    n_regular_detected: int
    ewr_regular: float | None
    """EWR over the injected (non-outage) episodes only."""
    k_mean: float | None = None
    k_std: float | None = None
    k_max_seen: float | None = None
    k_jitter: float | None = None
    """mean |k_{t+1} - k_t| (threshold jitter)."""
    bound_tickets: float | None = None
    """(k_max - k_min) / eta + N: the deterministic any-window excess bound in tickets."""
    max_window_excess: float | None = None
    """max over windows [s, t] of sum (O_u - r* N_u) (realised; must be <= bound_tickets)."""
    monthly_total: list[int] = []
    monthly_months: list[float] = []


class SeedInfo(_Strict):
    seed: int
    n_units: int
    n_scored: int
    n_outage: int
    outage_onset: str | None
    n_masked: int


class Result(ExperimentResult):
    rows: list[Row]
    seeds_info: list[SeedInfo]


# ─── Controller ──────────────────────────────────────────────────────────────


def daily_z_stat(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, groups: Literal["string", "fleet"], feature: str = "Values"
) -> pd.DataFrame:
    """daily_z's statistic on the monitored days (centred peer residual, daily cross-sectional robust z)."""
    _, r_mon = _residuals(X_history, X_monitor, feature, groups, True, True)
    return _e15._robust_daily_z(r_mon)


def control(
    z: pd.DataFrame, observed: pd.DataFrame, budget: float, ctl: Controller, n: int = 3
) -> tuple[pd.DataFrame, np.ndarray, float, float]:
    """``ratecontrol.rate_control`` with k0 = daily_z's default cut. Returns (alarms, k_t, eta, realised max excess)."""
    alarms, k_t, eta = rate_control(z, observed, budget=budget, gain=ctl.gain, k0=_e15.k_of(budget),
                                    k_min=ctl.k_min, k_max=ctl.k_max, n=n, exempt=ctl.robust)  # fmt: skip
    a = alarms.to_numpy()
    fed = a & ~np.vstack([np.zeros((1, a.shape[1]), dtype=bool), a[:-1]])
    if ctl.robust is not None:
        zz = z.to_numpy(dtype=float)
        fed = fed & ~(~np.isnan(zz) & (zz < -ctl.robust))
    errs = fed.sum(axis=1) - _e15.alpha_of(budget) * observed.to_numpy(bool).sum(axis=1)
    # realised max over windows of the cumulative excess (max subarray sum)
    best = cur = 0.0
    for e in errs:
        cur = max(e, cur + e)
        best = max(best, cur)
    return alarms, k_t.to_numpy(), eta, float(best)


def ratectl(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, budget: float, ctl: Controller, groups: Literal["string", "fleet"]
) -> tuple[pd.DataFrame, np.ndarray, float, float]:
    z = daily_z_stat(X_history, X_monitor, groups)
    observed = X_monitor["Values"].notna()
    return control(z, observed, budget, ctl)


# ─── Outages (experiment-local) ──────────────────────────────────────────────


def _add_outages(data: Any, entries: pd.Series, config: Config, seed: int) -> tuple[Any, str | None, int]:
    m = config.outage_units
    if m == 0:
        return data, None, 0
    rng = np.random.default_rng(20_000 + seed)
    X = data.X.copy()
    v = X[data.feature]
    idx = v.index
    start = idx.get_loc(entries.min()) + 30
    stop = len(idx) - config.outage_days - 30
    onset_pos = int(rng.integers(start, stop))
    eps = next(iter(data.labels.values()))
    busy = set(eps["unit"])
    free = [u for u in v.columns if u not in busy and u in entries.index]
    units = list(rng.choice(free, size=min(m, len(free)), replace=False))
    on, en = idx[onset_pos], idx[onset_pos + config.outage_days - 1]
    lost = data.lost_energy.copy()
    rows = []
    for u in units:
        sl = (idx >= on) & (idx <= en)
        before = X.loc[sl, (data.feature, u)].copy()
        X.loc[sl, (data.feature, u)] = before * (1 - config.outage_depth)
        lost.loc[sl, u] = lost.loc[sl, u].fillna(0.0) + (before * config.outage_depth).fillna(0.0)
        rows.append({"unit": u, "cls": "outage", "depth": config.outage_depth, "onset": on, "end": en})
    key = next(iter(data.labels))
    new = pd.concat([eps, pd.DataFrame(rows, columns=EPISODE_COLUMNS)], ignore_index=True)
    dtype = eps["onset"].dtype if len(eps) else idx.dtype
    new = new.astype({"onset": dtype, "end": dtype})
    data = data.model_copy(update={"X": X, "lost_energy": lost, "labels": {key: new}})
    return data, str(on.date()), len(units)


# ─── Scoring ─────────────────────────────────────────────────────────────────


def _row(alarms: pd.DataFrame, ctx: Any, **keys: Any) -> Row:
    s = _e12._score(alarms, ctx, True)
    months, by_month = _e12._exposure(ctx)
    tickets = tickets_from_alarms(alarms)
    opened = _e12._month(pd.Index(tickets["open"]))
    tot_m = [int((opened == mo).sum()) for mo in ctx.months]
    ok = [i for i, mm in enumerate(by_month) if mm >= 0.5 * float(np.median(by_month))]
    worst_t = max(100 * tot_m[i] / by_month[i] for i in ok)
    worst_f = max(100 * s["n_false_by_month"][i] / by_month[i] for i in ok)
    ttd = np.array([t for t in s["ttd"] if t is not None], dtype=float)
    reg = (ctx.scored["cls"] != "outage").to_numpy()
    rec = np.asarray(s["recovered"])
    lost = np.asarray(ctx.lost)
    det = np.array([t is not None for t in s["ttd"]])
    ewr_reg = float((rec[reg] * lost[reg]).sum() / lost[reg].sum()) if reg.any() and lost[reg].sum() > 0 else None
    return Row(
        **keys, n_tickets=s["n_tickets"], n_false=s["n_false"], unit_months=months,
        total_rate=100 * s["n_tickets"] / months, ft_rate=100 * s["n_false"] / months,
        worst_month_total=worst_t, worst_month_false=worst_f, ewr=s["ewr"], n_scored=len(s["ttd"]),
        n_detected=len(ttd), ttd_median=float(np.median(ttd)) if len(ttd) else None,
        ttd_p90=float(np.percentile(ttd, 90)) if len(ttd) else None, n_ttd_le_7=int((ttd <= 7).sum()),
        n_regular=int(reg.sum()), n_regular_detected=int(det[reg].sum()) if len(det) else 0, ewr_regular=ewr_reg,
        monthly_total=tot_m, monthly_months=[round(x, 4) for x in by_month],
    )  # fmt: skip


def _total_rate(alarms: pd.DataFrame, months: float) -> float:
    return 100 * len(tickets_from_alarms(alarms)) / months


def _match(fn, months: float, target: float, lo: float, hi: float, iters: int = 14) -> tuple[float, pd.DataFrame]:
    """Smallest knob in [lo, hi] (larger = fewer tickets) whose total rate is <= target (bisection)."""
    a_hi = fn(hi)
    if _total_rate(a_hi, months) > target:
        return hi, a_hi
    best = (hi, a_hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        a = fn(mid)
        if _total_rate(a, months) <= target:
            hi, best = mid, (mid, a)
        else:
            lo = mid
    return best


RULE_XY_GRID = [round(0.04 + 0.01 * i, 2) for i in range(27)]
"""x in 0.04 .. 0.30 for rule_xy's equal-rate match."""


def _grid(fn, months: float, target: float, grid: list[float]) -> tuple[float, pd.DataFrame]:
    """Grid knob whose total rate is largest among those <= target (else the smallest-rate knob)."""
    runs = [(x, fn(x)) for x in grid]
    rates = [_total_rate(a, months) for _, a in runs]
    ok = [i for i, r in enumerate(rates) if r <= target]
    i = max(ok, key=lambda j: rates[j]) if ok else int(np.argmin(rates))
    return runs[i]


# ─── Run ─────────────────────────────────────────────────────────────────────


def _seed(config: Config, seed: int, cache: dict[str, Any]) -> tuple[list[Row], SeedInfo]:
    rows: list[Row] = []
    data = _e12._fleet(config, seed, cache)
    entries = _e12._entries(data.X, config.burn_in, data.feature, "fleet", config.split_min_units)
    data, onset, n_out = _add_outages(data, entries, config, seed)
    cohorts = _e12._cohorts(entries)
    if len(cohorts) != 1:
        raise RuntimeError("the fleet-wide controller expects one entry cohort")
    entry, units = cohorts[0]
    H, M = data.X.loc[data.X.index < entry], data.X.loc[data.X.index >= entry]
    label = next(iter(data.labels))
    ctx = _e12._context(data, data.labels[label], entries, cohorts, config)
    months = _e12._exposure(ctx)[0]
    n_units = data.X[data.feature].shape[1]
    info = SeedInfo(seed=seed, n_units=n_units, n_scored=len(ctx.scored), n_outage=n_out, outage_onset=onset,
                    n_masked=int(data.n_masked))  # fmt: skip
    z = daily_z_stat(H, M, config.groups)
    observed = M["Values"].notna()

    def full(a: pd.DataFrame) -> pd.DataFrame:
        return a.reindex(columns=units).fillna(False).astype(bool)

    def dz(k: float) -> pd.DataFrame:
        return full(_e15._hold(_e15._condition(z.lt(-k), z.notna()), 3))

    def rx(x: float) -> pd.DataFrame:
        return full(rule_xy(H, M, threshold=x, groups=config.groups))

    def qp(q: float) -> pd.DataFrame:
        return full(_e15.quota(H, M, threshold=q, paced=True, groups=config.groups))

    for B in config.budgets:
        target = None
        for name, ctl in config.controllers.items():
            a, ks, eta, excess = control(z, observed, B, ctl)
            r = _row(full(a), ctx, seed=seed, budget=B, method=name, mode="ctl", knob=None)
            r = r.model_copy(update={
                "k_mean": float(ks.mean()), "k_std": float(ks.std()), "k_max_seen": float(ks.max()),
                "k_jitter": float(np.abs(np.diff(ks)).mean()) if len(ks) > 1 else 0.0,
                "bound_tickets": (ctl.k_max - ctl.k_min) / eta + n_units, "max_window_excess": excess,
            })  # fmt: skip
            rows.append(r)
            if name == config.primary:
                target = r.total_rate
        W = _e12._window(B, n_units, config.min_window)

        def cp(th: float, W: int = W) -> pd.DataFrame:
            return full(conformal_peer(H, M, threshold=th, window=W, groups=config.groups, smooth=7,
                                       low_energy_gate=True))  # fmt: skip

        defaults = {
            "daily_z": (_e15.k_of(B), dz), "rule_xy": (0.2, rx), "conformal_peer": (-math.log10(_e15.alpha_of(B)), cp),
            "quota_paced": (float(_e15.quota_count(B, n_units)), qp),
        }  # fmt: skip
        for base in config.baselines:
            knob, fn = defaults[base]
            rows.append(_row(fn(knob), ctx, seed=seed, budget=B, method=base, mode="default", knob=knob))
        if target is None:
            continue
        ranges = {"daily_z": (0.5, 12.0), "conformal_peer": (0.0, 8.0)}
        for base in config.matched:
            fn = defaults[base][1]
            if base == "rule_xy":  # ticket count is not monotone in x (runs merge): grid, largest rate <= target
                knob, a = _grid(fn, months, target, RULE_XY_GRID)
            else:
                knob, a = _match(fn, months, target, *ranges[base])
            rows.append(_row(a, ctx, seed=seed, budget=B, method=base, mode="matched", knob=knob))
    return rows, info


def run(config: Config) -> Result:
    cache: dict[str, Any] = {}
    if isinstance(config.fleet, _e12.PvdaqFleet):
        X = load_pvdaq_2107() if config.fleet.system == "2107" else load_pvdaq_9069()
        if config.period is not None:
            X = X.loc[config.period[0] : config.period[1]]
        cache["pvdaq"] = X
    rows: list[Row] = []
    info: list[SeedInfo] = []
    for seed in config.seeds:
        r, i = _seed(config, seed, cache)
        rows += r
        info.append(i)
    return Result(rows=rows, seeds_info=info)
