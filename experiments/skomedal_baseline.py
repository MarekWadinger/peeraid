"""Skomedal-style history-calibrated baseline (our reading of ``Skomedal2021SmallPowerLosses``, IEEE JPV 11(3)).

Answers review R3 / opponent point 5 (``research/results/review_track_c.md``): does a proper multi-year, seasonally
adjusted, history-calibrated CUSUM hold the false-ticket budget on held-out PV, and how does its power compare with
the concurrent conformal monitor? Design and decision rule: ``experiments/skomedal_preregistration.md`` (binding for
the P2 run). Shared code of the ``skomedal_<fleet>`` runs (thin wrappers + TOML); summary:
``uv run python experiments/skomedal_summarise.py``.

Fleet and scoring = the E12 H2 protocol (``experiments/e12_heldout.py``, imported): PVDAQ frame cut to
``Config.period`` first, real events masked by the fixed label-free rule, then ``inject_pv_episodes`` (Values only,
faulty share 0.04); one common split at ``monitor_start`` (history = all earlier days of the frame, > 1 year; no
recalibration); scoring by ``_score`` (``ticket_metrics``, lag 2 d, grace 2 d; per-ticket false recount, false
tickets by calendar month, per-episode TTD and recovered share). Episodes with onset in the history contaminate it
and are not scored (E12 burn-in rule).

The Skomedal pipeline per unit j (paper section in brackets; deviations marked DEV):

1. Relative yield y_rel = (Y_j - median_group Y) / median_group Y x 100 % (eq. 1) = 100 x ``peer_residuals``.
   DEV-1: daily energy only, so no intraday clear-sky / AOI filter (III-B2); the pre-registered low-energy gate
   (bottom 10 % of the trailing 30 days' fleet-median energy -> NaN) that every other detector uses stands in.
   No STC-rating normalisation (unknown); a constant rating mismatch is absorbed by x_0 (III-D).
2. Seasonal component SC_j (III-C, eq. 2). DEV-2: the paper uses statsmodels STL (period 365) on the whole series.
   STL needs >= 2 full periods (the history here has ~14 months), statsmodels is not installed, and STL on the
   whole series would use the monitored days (not causal). Stand-in: a per-unit robust annual Fourier profile
   (``harmonics`` = 2 harmonics of the day of year, least squares with iterative 3-MAD trimming), fitted on the
   history only; SC = the profile without its intercept (the intercept goes to x_0). z = y_rel - SC.
3. Phase-I cleaning (III-E, eqs. 8-9), per unit on the history z: xi' = MAD(z - 31-day centred moving median);
   outliers z < median(z) - 3 xi' removed (z*); periods where the 31-day centred moving median of z* is
   < P75(z*) - 2 xi' removed; the 15 valid days at each end are excluded (window not full). Moving windows run over
   valid (non-NaN) days. The seasonal profile is then refitted on the in-control days only and z recomputed (DEV-3:
   one refinement pass, so a history fault does not shape SC). x_0 = median, xi = MAD (unscaled) of the in-control
   z ("CUSUM median", III-D2). Units with fewer than ``min_in_control`` in-control days are not monitored (never
   alarm; counted).
4. CUSUM median (eq. 5): C_t = min(0, C_{t-1} + z_t - (x_0 - k xi)), alarm while C_t < -LCL = -h xi (eq. 3); C is
   floored at -1.25 LCL (Fig. 2 caption) so a ticket closes after a fault ends. NaN days hold C and the alarm.
5. Parameters (III-F, IV). The paper brute-forces (h, k) on the field data with synthetic step faults delta x MAD_j
   (delta in {1, 2, 2.5, 3, 4, 5, 10, 20, 30, 50}), minimising the average detection time ADT_delta under a maximum
   false-positive rate (false alarms in < 1 % of units over 10 years) and a maximum false-negative rate (< 10 % of
   faults undetected after one year); the chosen combination is "first the one that makes the control chart able to
   detect the smallest changes, and secondly gives the smallest ADT". Here, per seed and budget B, from the history
   only (label-free):
   - FP constraint (DEV-4: the budget B replaces the 10-year rule, which corresponds to ~0.008 false tickets per 100
     unit-months and cannot be estimated from ~300 unit-months of history): for each k in ``k_grid``, h_k = the
     smallest h on ``h_grid`` whose replayed false-ticket rate on the history z of every monitored unit is <= B
     ("replay" variant): the chart runs over all valid history days; tickets touching a Phase-I out-of-control period
     (eq. 9) are presumed true, and those days are not exposure (the paper counts false positives over the records
     of the strings Phase I deems fault-free; the E12 masking has already set the strong real events to NaN). An
     untrimmed replay (every ticket false) was tried first on P1 and is infeasible: no h <= 2000 xi meets B = 2,
     because units with long sub-threshold history deficits alarm at any h. "strict"
     variant: the smallest h with zero replayed tickets (the observable surrogate of the 10-year rule; budget-free).
     "clean_replay" ablation: the replay runs on the Phase-I in-control days only (out-of-control days NaN, state
     held; exposure = in-control unit-days). Added after the first P1 (design) run, where this replay, then the
     primary, gave 7-21 x B on 9069: x_0 is the median of the cleaned (low-tail-removed) z, so the cleaned replay is
     optimistic in sample.
   - k: synthetic step faults z - delta xi_j on the in-control history days (others NaN) from each unit's first
     such day; detected if the chart
     alarms within the history (~1 year; DEV-5: the paper injects from day 366 of a multi-year record). For delta
     ascending, the first delta at which some k has a false-negative share < 10 % selects the k with the smallest
     ADT at that delta (ties: smaller k).
   - "noseason" ablation: SC = 0 (no seasonal correction), otherwise identical to "replay".
   - "fullx0" (post-hoc, added after the pre-registered P2 run, never decisive): x_0 = median and xi = MAD of z
     over all valid history days instead of the Phase-I in-control days, otherwise identical to "replay". On P2
     Phase I kept only ~24 % of the history days, so the in-control x_0 sat ~3 xi above the typical monitored z;
     this variant asks whether that cleaning step, rather than the history calibration as such, drives the result.
6. Monitoring: C starts at 0 on ``monitor_start`` and runs over the whole monitoring period, no recalibration.

Baselines at their label-free defaults (as E12/E13/E15): conformal_peer (alpha = B / (100 DAYS_PER_MONTH), E12
window rule, smooth 7, gate), rule_xy (published x = 0.2, budget-free), E15 daily_z (k = -Phi^-1(alpha), n = 3),
fleet_cusum E11 headline calibrated with ``calibrate_threshold(trim="fleet")`` on the same history.

Stored (rows, exact counts, so the summary rebuilds from result.json): per (seed, method, budget) the ticket and
false-ticket counts, false ticket-days, EWR, per-episode TTD, false tickets by calendar month; per seed the months
and their exposure; per (seed, variant, budget) the Skomedal Phase-I diagnostics (k, h, replay rate, smallest
detectable delta, ADT, in-control share, xi).
"""

import importlib.util
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from anomalydetection.datasets import load_pvdaq_2107, load_pvdaq_9069
from anomalydetection.episodes import DAYS_PER_MONTH
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS, calibrate_threshold, peer_residuals


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_e12 = _sibling("e12_heldout")


def _daily_z(*args: Any, **kwargs: Any) -> pd.DataFrame:
    """E15 ``daily_z``, loaded inside the worker (its module's type aliases do not pickle by value)."""
    return _sibling("e15_baselines").daily_z(*args, **kwargs)


Variant = Literal["replay", "strict", "noseason", "clean_replay", "fullx0"]
Baseline = Literal["conformal_peer", "rule_xy", "daily_z", "fleet_cusum"]


# ─── Config ───────────────────────────────────────────────────────────────────


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SkomedalSpec(_Strict):
    """Fixed settings of the Skomedal-style pipeline (module docstring, steps 1-5)."""

    low_energy_gate: bool = True
    harmonics: PositiveInt = 2
    trim_iters: PositiveInt = 3
    trim_cut: PositiveFloat = 3.0
    window: PositiveInt = 31
    outlier_mult: PositiveFloat = 3.0
    period_mult: PositiveFloat = 2.0
    floor: PositiveFloat = 1.25
    """C is floored at -floor x LCL."""
    k_grid: Annotated[list[PositiveFloat], Field(min_length=1)] = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    h_min: PositiveFloat = 0.1
    h_max: PositiveFloat = 2000.0
    h_n: PositiveInt = 600
    deltas: Annotated[list[PositiveFloat], Field(min_length=1)] = [1, 2, 2.5, 3, 4, 5, 10, 20, 30, 50]
    fn_max: Annotated[float, Field(gt=0, lt=1)] = 0.10
    min_in_control: PositiveInt = 60


class Config(ExperimentConfig):
    fleet: _e12.PvdaqFleet
    period: tuple[date, date]
    """Frame kept before masking and injection (P2 = 2017-11-01..2023-12-31)."""
    monitor_start: date
    groups: Literal["string", "fleet"] = "string"
    budgets: Annotated[list[PositiveFloat], Field(min_length=1)] = [2.0, 5.0, 10.0]
    min_window: PositiveInt = 30
    skomedal: SkomedalSpec = SkomedalSpec()
    variants: Annotated[list[Variant], Field(min_length=1)] = ["replay", "strict", "noseason", "clean_replay"]
    baselines: list[Baseline] = ["conformal_peer", "rule_xy", "daily_z", "fleet_cusum"]
    conformal: dict[str, Any] = {"smooth": 7, "low_energy_gate": True}
    fleet_cusum: dict[str, Any] = {
        "scale": "daily", "llr": True, "centre": False, "delta_min": 0.05, "shrink": 0.5, "low_energy_gate": True,
    }  # fmt: skip
    lag: Annotated[int, Field(ge=0)] = 2
    grace: Annotated[int, Field(ge=0)] = 2
    n_jobs: PositiveInt = 4

    @model_validator(mode="after")
    def _consistent(self) -> "Config":
        if not self.period[0] < self.monitor_start <= self.period[1]:
            raise ValueError("need period start < monitor_start <= period end")
        if self.fleet.protocol != "injected":
            raise ValueError("the injected protocol only (a clean scoring reference)")
        return self


# ─── Result ───────────────────────────────────────────────────────────────────


class Row(_Strict):
    seed: int
    method: str
    budget: float | None
    n_tickets: int
    n_false: int
    n_false_days: int
    unit_months: float
    ewr: float | None
    ttd: list[int | None]
    """Per scored episode (in SeedInfo order): days from onset to the first true ticket, None = missed."""
    n_false_by_month: list[int]


class SeedInfo(_Strict):
    seed: int
    n_units: int
    n_units_monitored: int
    n_masked: int
    n_scored: int
    n_burn_in: int
    history: list[str]
    months: list[str]
    unit_months_by_month: list[float]
    episodes: list[dict[str, Any]]
    """Scored episodes: unit, cls, depth, onset, end."""
    lost: list[float]
    """Lost energy of each scored episode after the unit's entry."""


class SkDiag(_Strict):
    seed: int
    variant: str
    budget: float | None
    k: float
    h: float
    replay_rate: float
    """Replayed false tickets per 100 in-control unit-months on the cleaned history at (k, h)."""
    min_delta: float | None
    """Smallest synthetic delta with false-negative share < fn_max at the chosen k (None = none)."""
    adt: float | None
    """ADT (days) at min_delta, chosen k."""
    in_control_share: float
    """Median over units of in-control share of the valid history days."""
    xi_median: float
    """Median over monitored units of xi (unscaled MAD of in-control z, % points)."""
    n_unmonitored: int
    feasible: bool
    """False if no h on the grid met the false-positive constraint (h = h_max used)."""


class Result(ExperimentResult):
    fleet: str
    system: str
    period: list[str]
    monitor_start: str
    windows: dict[str, int]
    rows: list[Row]
    seeds_info: list[SeedInfo]
    diagnostics: list[SkDiag]


# ─── Skomedal pipeline ────────────────────────────────────────────────────────


def _mad(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def _design(index: pd.DatetimeIndex, harmonics: int) -> np.ndarray:
    theta = 2 * np.pi * (index.to_series().dt.dayofyear.to_numpy() - 1) / 365.25
    cols = [np.ones(len(index))]
    for m in range(1, harmonics + 1):
        cols += [np.cos(m * theta), np.sin(m * theta)]
    return np.column_stack(cols)


def _season_fit(y: np.ndarray, D: np.ndarray, use: np.ndarray, iters: int, cut: float) -> np.ndarray:
    """Least-squares annual Fourier fit on ``use`` days with iterative trimming at ``cut`` x 1.4826 MAD."""
    ok = use & np.isfinite(y)
    beta = np.zeros(D.shape[1])
    for _ in range(iters + 1):
        if ok.sum() < 2 * D.shape[1]:
            return beta
        beta = np.linalg.lstsq(D[ok], y[ok], rcond=None)[0]
        res = y - D @ beta
        r_ok = res[use & np.isfinite(y)]
        scale = 1.4826 * _mad(r_ok)
        if not np.isfinite(scale) or scale <= 0:
            return beta
        ok = use & np.isfinite(y) & (np.abs(res - np.median(r_ok)) <= cut * scale)
    return beta


def _phase1(z: pd.Series, spec: SkomedalSpec) -> tuple[pd.Series, pd.Series]:
    """(in-control mask, out-of-control period mask) of one unit's history z (eqs. 8-9); windows over valid days,
    edges excluded from the in-control days (not flagged as periods)."""
    zv = z.dropna()
    out = pd.Series(False, index=z.index)
    flag = pd.Series(False, index=z.index)
    if len(zv) <= spec.window:
        return out, flag
    w = spec.window
    mm = zv.rolling(w, center=True, min_periods=w).median()
    xi_p = _mad((zv - mm).to_numpy())
    outlier = zv < zv.median() - spec.outlier_mult * xi_p
    zs = zv[~outlier]
    mm2 = zs.rolling(w, center=True, min_periods=w).median()
    period = mm2 < zs.quantile(0.75) - spec.period_mult * xi_p
    keep = mm2.notna() & ~period
    out.loc[keep.index[keep.to_numpy()]] = True
    flag.loc[period.index[period.to_numpy()]] = True
    return out, flag


class _Unit(BaseModel):
    """Phase-I output of the fleet: z on history and monitoring, x_0, xi, in-control mask."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    z_hist: pd.DataFrame
    z_mon: pd.DataFrame
    in_control: pd.DataFrame
    ooc_period: pd.DataFrame
    """History days in a Phase-I out-of-control period (eq. 9)."""
    x0: np.ndarray
    xi: np.ndarray
    monitored: np.ndarray
    x0_all: np.ndarray
    """Post-hoc variant "fullx0": median of z over all valid history days (no Phase-I cleaning)."""
    xi_all: np.ndarray


def _prepare(
    hist: pd.DataFrame, mon: pd.DataFrame, spec: SkomedalSpec, groups: Literal["string", "fleet"], season: bool
) -> _Unit:
    full = pd.concat([hist, mon])
    y = 100 * peer_residuals(full, "Values", groups, spec.low_energy_gate)
    y_h, y_m = y.iloc[: len(hist)], y.iloc[len(hist) :]
    D_h, D_m = (
        _design(pd.DatetimeIndex(y_h.index), spec.harmonics),
        _design(pd.DatetimeIndex(y_m.index), spec.harmonics),
    )
    z_h, z_m = y_h.copy(), y_m.copy()
    inc = pd.DataFrame(False, index=y_h.index, columns=y_h.columns)
    ooc = inc.copy()
    x0, xi = np.full(y.shape[1], np.nan), np.full(y.shape[1], np.nan)
    x0_all, xi_all = x0.copy(), xi.copy()
    for j, unit in enumerate(y.columns):
        yh = y_h[unit].to_numpy(float)
        use = np.isfinite(yh)
        if season:
            beta = _season_fit(yh, D_h, use, spec.trim_iters, spec.trim_cut)
            mask = _phase1(pd.Series(yh - D_h[:, 1:] @ beta[1:], index=y_h.index), spec)[0].to_numpy()
            beta = _season_fit(yh, D_h, mask, 0, spec.trim_cut)  # refit on in-control days only (DEV-3)
            zh = yh - D_h[:, 1:] @ beta[1:]
            z_h[unit] = zh
            z_m[unit] = y_m[unit].to_numpy(float) - D_m[:, 1:] @ beta[1:]
        mask_s, flag_s = _phase1(z_h[unit], spec)
        mask = mask_s.to_numpy()
        inc[unit] = mask
        ooc[unit] = flag_s.to_numpy()
        zin = z_h[unit].to_numpy(float)[mask]
        if len(zin) >= spec.min_in_control:
            x0[j], xi[j] = float(np.median(zin)), _mad(zin)
        zall = z_h[unit].to_numpy(float)
        zall = zall[np.isfinite(zall)]
        if len(zall) >= spec.min_in_control:
            x0_all[j], xi_all[j] = float(np.median(zall)), _mad(zall)
    monitored = np.isfinite(xi) & (xi > 0)
    return _Unit(
        z_hist=z_h,
        z_mon=z_m,
        in_control=inc,
        ooc_period=ooc,
        x0=x0,
        xi=xi,
        monitored=monitored,
        x0_all=x0_all,
        xi_all=xi_all,
    )


def _cusum(
    z: np.ndarray,
    x0: np.ndarray,
    xi: np.ndarray,
    k: float,
    lcl: np.ndarray,
    shift: np.ndarray,
    floor: float,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """CUSUM median over rows of z (T x N) for M parallel settings: lcl, shift are (M, N) (z_eff = z - shift).

    Returns (tickets per (M, N) not touching an ``exclude`` day (T x N), first alarm row per (M, N), -1 = none;
    alarms T x N if M == 1 else None)."""
    M, N = lcl.shape
    C = np.zeros((M, N))
    prev = np.zeros((M, N), dtype=bool)
    taint = np.zeros((M, N), dtype=bool)
    ex = np.zeros(z.shape, dtype=bool) if exclude is None else exclude
    starts = np.zeros((M, N), dtype=int)
    first = np.full((M, N), -1)
    out = np.zeros(z.shape, dtype=bool) if M == 1 else None
    ref = x0 - k * xi
    for t in range(z.shape[0]):
        zt = z[t]
        valid = np.isfinite(zt)
        cand = np.maximum(np.minimum(0.0, C + (np.nan_to_num(zt) - shift - ref)), -floor * lcl)
        C = np.where(valid, cand, C)
        a = -lcl > C
        ended = prev & ~a
        starts += ended & ~taint
        taint = np.where(a, np.where(prev, taint, False) | ex[t], False)
        first = np.where((first < 0) & a, t, first)
        prev = a
        if out is not None:
            out[t] = a[0]
    starts += prev & ~taint
    return starts, first, out


def _calibrate(u: _Unit, spec: SkomedalSpec, budget: float | None, clean: bool = False) -> dict[str, Any]:
    """(k, h) from the history (module docstring step 5); budget None = "strict" (zero replayed tickets).

    ``clean`` = replay on the Phase-I in-control days only (ablation "clean_replay"); default = the raw history z
    of every monitored unit (all valid days), as the paper counts false positives on whole strings' records."""
    m = u.monitored
    z = u.z_hist.to_numpy(float)[:, m]
    ooc = u.ooc_period.to_numpy(bool)[:, m]
    inc = u.in_control.to_numpy(bool)[:, m] if clean else np.isfinite(z) & ~ooc
    z_in = np.where(inc, z, np.nan) if clean else z
    exclude = None if clean else ooc
    x0, xi = u.x0[m], u.xi[m]
    exposure = inc.sum() / DAYS_PER_MONTH
    h_grid = np.geomspace(spec.h_min, spec.h_max, spec.h_n)
    dayno = np.asarray((pd.DatetimeIndex(u.z_hist.index) - u.z_hist.index[0]).days, dtype=float)
    first_in = np.array([np.flatnonzero(inc[:, j])[0] if inc[:, j].any() else 0 for j in range(z.shape[1])])
    cands = []
    for k in spec.k_grid:
        lcl = h_grid[:, None] * xi[None, :]
        starts, _, _ = _cusum(z_in, x0, xi, k, lcl, np.zeros_like(lcl), spec.floor, exclude)
        rate = 100 * starts.sum(axis=1) / exposure
        ok = rate <= (0.0 if budget is None else budget)
        feasible = bool(ok.any())
        i = int(np.flatnonzero(ok)[0]) if feasible else len(h_grid) - 1
        h = float(h_grid[i])
        d = np.asarray(spec.deltas, dtype=float)
        lcl_d = np.repeat(h * xi[None, :], len(d), axis=0)
        _, first, _ = _cusum(np.where(inc, z, np.nan), x0, xi, k, lcl_d, d[:, None] * xi[None, :], spec.floor)
        fn = (first < 0).mean(axis=1)
        dt = dayno[np.clip(first, 0, None)] - dayno[first_in][None, :]
        adt = np.array([dt[q][first[q] >= 0].mean() if (first[q] >= 0).any() else np.inf for q in range(len(d))])
        feas = np.flatnonzero(fn < spec.fn_max)
        q = int(feas[0]) if len(feas) else None
        cands.append({"k": float(k), "h": h, "replay_rate": float(rate[i]),
                      "min_delta": None if q is None else float(d[q]), "q": q,
                      "adt": None if q is None else float(adt[q]), "feasible": feasible})  # fmt: skip
    ranked = sorted(cands, key=lambda c: (not c["feasible"], np.inf if c["q"] is None else c["q"], c["adt"] or np.inf,
                                          c["k"]))  # fmt: skip
    return ranked[0]


def skomedal_alarms(u: _Unit, cal: dict[str, Any], spec: SkomedalSpec) -> pd.DataFrame:
    m = u.monitored
    z = u.z_mon.to_numpy(float)[:, m]
    lcl = cal["h"] * u.xi[m][None, :]
    _, _, a = _cusum(z, u.x0[m], u.xi[m], cal["k"], lcl, np.zeros_like(lcl), spec.floor)
    out = pd.DataFrame(False, index=u.z_mon.index, columns=u.z_mon.columns)
    if a is not None:
        out.loc[:, u.z_mon.columns[m]] = a
    return out


# ─── One seed ─────────────────────────────────────────────────────────────────


def _load(config: Config) -> pd.DataFrame:
    X = load_pvdaq_2107() if config.fleet.system == "2107" else load_pvdaq_9069()
    return X.loc[pd.Timestamp(config.period[0]) : pd.Timestamp(config.period[1])]


def _seed(config: Config, seed: int) -> dict[str, Any]:
    cache: dict[str, Any] = {"pvdaq": _load(config)}
    data = _e12._pvdaq(config.fleet, seed, cache)
    start = pd.Timestamp(config.monitor_start)
    X = data.X
    hist, mon = X.loc[X.index < start], X.loc[X.index >= start]
    mon_obs = mon["Values"].notna()
    units = [str(u) for u in mon_obs.columns[mon_obs.any().to_numpy()]]
    entries = pd.Series({u: mon.index[0] for u in units}, dtype=X.index.dtype)
    cohorts = _e12._cohorts(entries)
    ctx = _e12._context(data, data.labels["injected"], entries, cohorts, config)
    months_total, by_month = _e12._exposure(ctx)
    n_units = X["Values"].shape[1]
    rows: list[Row] = []
    diags: list[SkDiag] = []

    def record(method: str, B: float | None, alarms: pd.DataFrame) -> None:
        s = _e12._score(alarms[units], ctx, recall=True)
        rows.append(Row(seed=seed, method=method, budget=B, n_tickets=s["n_tickets"], n_false=s["n_false"],
                        n_false_days=s["n_false_days"], unit_months=months_total, ewr=s["ewr"], ttd=s["ttd"],
                        n_false_by_month=s["n_false_by_month"]))  # fmt: skip

    spec = config.skomedal
    prepared = {}
    for variant in config.variants:
        season = variant != "noseason"
        if season not in prepared:
            prepared[season] = _prepare(hist, mon, spec, config.groups, season)
        u = prepared[season]
        if variant == "fullx0":  # post-hoc (not pre-registered): x_0, xi from all valid history days
            u = u.model_copy(update={"x0": u.x0_all, "xi": u.xi_all,
                                     "monitored": np.isfinite(u.xi_all) & (u.xi_all > 0)})  # fmt: skip
        n_off = int((~u.monitored).sum())
        share = float(np.median(u.in_control.sum() / u.z_hist.notna().sum().clip(lower=1)))
        xi_med = float(np.median(u.xi[u.monitored]))
        for B in [None] if variant == "strict" else config.budgets:
            cal = _calibrate(u, spec, B, clean=variant == "clean_replay")
            record(f"skomedal_{variant}", B, skomedal_alarms(u, cal, spec))
            diags.append(SkDiag(seed=seed, variant=variant, budget=B, k=cal["k"], h=cal["h"],
                                replay_rate=cal["replay_rate"], min_delta=cal["min_delta"], adt=cal["adt"],
                                in_control_share=share, xi_median=xi_med, n_unmonitored=n_off,
                                feasible=cal["feasible"]))  # fmt: skip

    base: dict[str, Any] = {"groups": config.groups, "feature": "Values"}
    conf_p = {**config.conformal, **base}
    cusum_p = {**config.fleet_cusum, **base}
    rule_p = {"low_energy_gate": True, **base}
    if "rule_xy" in config.baselines:
        record("rule_xy", None, PEER_METHODS["rule_xy"](hist, mon, threshold=None, **rule_p))
    for B in config.budgets:
        if "conformal_peer" in config.baselines:
            W = _e12._window(B, n_units, config.min_window)
            record("conformal_peer", B, PEER_METHODS["conformal_peer"](hist, mon, budget=B, window=W, **conf_p))
        if "daily_z" in config.baselines:
            record("daily_z", B, _daily_z(hist, mon, budget=B, groups=config.groups))
        if "fleet_cusum" in config.baselines:
            cal = calibrate_threshold("fleet_cusum", hist, budget=B, trim="fleet", **cusum_p)
            record("fleet_cusum", B, PEER_METHODS["fleet_cusum"](hist, mon, threshold=cal.threshold, **cusum_p))

    eps = [
        {"unit": str(r["unit"]), "cls": str(r["cls"]), "depth": float(r["depth"]),
         "onset": _e12._date(r["onset"]), "end": _e12._date(r["end"])}
        for r in ctx.scored.to_dict("records")
    ]  # fmt: skip
    info = SeedInfo(seed=seed, n_units=n_units, n_units_monitored=len(units), n_masked=int(data.n_masked),
                    n_scored=len(ctx.scored), n_burn_in=len(ctx.episodes) - len(ctx.scored),
                    history=[_e12._date(hist.index[0]), _e12._date(hist.index[-1])], months=ctx.months,
                    unit_months_by_month=by_month, episodes=eps, lost=list(ctx.lost))  # fmt: skip
    return {"rows": rows, "info": info, "diags": diags}


def run(config: Config) -> Result:
    out = Parallel(n_jobs=config.n_jobs)(delayed(_seed)(config, s) for s in config.seeds)
    X = _load(config)
    n_units = X["Values"].shape[1]
    return Result(
        fleet=config.fleet.name, system=config.fleet.system, period=[str(d) for d in config.period],
        monitor_start=str(config.monitor_start),
        windows={str(B): _e12._window(B, n_units, config.min_window) for B in config.budgets},
        rows=[r for o in out for r in o["rows"]], seeds_info=[o["info"] for o in out],
        diagnostics=[d for o in out for d in o["diags"]],
    )  # fmt: skip
