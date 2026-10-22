# type: ignore
"""Shared code of the false-alarm-rate evaluation (``jam_*`` runs): folds, statistics, methods, scoring.

Not an experiment (no TOML). Bar: ``research/JOURNAL_DECISION_CONTROLLER.md`` (v4: G1, G2, G3, G6; adaptive model +
fixed rule). Method and alpha(epsilon): ``jam_engine``. Protocol and frozen configurations:
``experiments/jam_preregistration.md``. Runs: ``jam_design`` (walk-forward grid on the DESIGN fleets), ``jam_eval``
(held-out fleets), ``jam_mask`` (persistent-fault scenario). Summary: ``experiments/jam_summarise.py``.

Target: epsilon false alarms per unit-year; the controller budget is B = epsilon x 100 / 12 tickets per 100
unit-months, i.e. r* = B / (100 DAYS_PER_MONTH) = epsilon / 365.25 openings per unit-day (``budget_of``).

A fold = a frame cut at ``mon_end``, history = rows before ``hist_end`` (expanding), monitored = the rest; one strictly
causal forward pass. Units with < 30 valid history days are not monitored (their statistics are NaN in every
method) and are excluded from every method's exposure and counts.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from anomalydetection.baselines_rate import (
    bridges_threshold,
    farouq_pvalues,
    martinez_gil,
    shin_cfar,
)
from anomalydetection.controller import (
    FleetScore,
    _loop,
    _tickets,
    aci,
    conformal_pid,
    fleet_score,
    gaussian_cut,
    open_loop,
    ticket_controller,
)
from anomalydetection.episodes import DAYS_PER_MONTH, TICKET_COLUMNS, alarm_metrics, ticket_metrics, tickets_from_alarms

DAYS_PER_YEAR = 365.25
GRACE = 2
LAG = 2
EPS_GRID = (0.1, 0.25, 0.5, 1.0)
PRIMARY_EPS = 0.5
STATS = ("daily_z", "leloux", "conformal_rank", "fast")
DATA = Path("data/external")


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_jpv = _sibling("jpv_core")
_jreal = _sibling("jreal_core")
_b = _jreal._b
_sk = _jreal._sk
_sb = None  # d5sb_core, loaded on first use of safeband (needs the side venv)


def budget_of(eps: float) -> float:
    """B (tickets per 100 unit-months) of epsilon false alarms per unit-year: r* = epsilon / 365.25 per unit-day."""
    return eps * 100.0 * DAYS_PER_MONTH / DAYS_PER_YEAR


def eps_of(budget: float) -> float:
    return budget * DAYS_PER_YEAR / (100.0 * DAYS_PER_MONTH)


def r_star(eps: float) -> float:
    return eps / DAYS_PER_YEAR


# ─── Folds ────────────────────────────────────────────────────────────────────


@dataclass
class Fold:
    fleet: str
    name: str
    X: pd.DataFrame
    """("Values", unit) frame up to mon_end (inclusive)."""
    hist_end: pd.Timestamp
    """First monitored day."""
    episodes: pd.DataFrame
    lost: pd.DataFrame
    groups: str = "string"
    exempt: pd.DataFrame | None = None
    role: str = "design"
    extra: dict[str, Any] = field(default_factory=dict)
    _ctx: dict[Any, Any] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> str:
        return f"{self.fleet}:{self.name}"


def _slice(fleet: str, name: str, X: pd.DataFrame, episodes: pd.DataFrame, lost: pd.DataFrame, hist_end: pd.Timestamp,
           mon_end: pd.Timestamp, groups: str, exempt: pd.DataFrame | None, role: str) -> Fold:  # fmt: skip
    Xs = X.loc[X.index <= mon_end]
    ex = None if exempt is None else exempt.loc[exempt.index <= mon_end]
    return Fold(fleet, name, Xs, hist_end, episodes, lost.loc[lost.index <= mon_end], groups, ex, role)


def year_folds(fleet: str, X: pd.DataFrame, episodes: pd.DataFrame, lost: pd.DataFrame, history_end: pd.Timestamp,
               groups: str, exempt: pd.DataFrame | None, role: str, last: str | None = None,
               min_days: int = 180) -> list[Fold]:  # fmt: skip
    """Expanding walk-forward folds: monitored = the rest of the first calendar year, then each following year."""
    end = pd.Timestamp(last) if last else X.index[-1]
    starts = [history_end] + [pd.Timestamp(f"{y}-01-01") for y in range(history_end.year + 1, end.year + 1)]
    folds = []
    for s in starts:
        e = min(pd.Timestamp(f"{s.year}-12-31"), end)
        if (e - s).days + 1 < min_days:
            continue
        folds.append(_slice(fleet, str(s.year), X, episodes, lost, s, e, groups, exempt, role))
    return folds


def real_folds(name: str, last: str | None = None, role: str = "design") -> list[Fold]:
    """Calendar-year folds of a jreal fleet (real labels): 2107, hot_design, hot_ho, care_*."""
    f = _jreal.build_fleet(name)
    X = f.X
    return year_folds(name, X, f.episodes, f.lost, f.history_end, "string", f.exempt, role, last)


def jpv_fold(fold: Any, seed: int = 0, name: str | None = None) -> Fold:
    """An injected-fault fold of ``jpv_core`` (real events masked, ``inject_pv_episodes`` share of the fold)."""
    case = _jpv.build_case(fold, "std", seed)
    nm = name or f"{fold.name}" + (f"_s{seed}" if fold.fleet == "syn" else "")
    return Fold(fold.fleet, nm, case.X, case.ms, case.episodes, case.lost, case.groups, None, "design",
                {"seed": seed, "n_masked": case.n_masked})  # fmt: skip


def design_tasks() -> list[dict[str, Any]]:
    """One task per injected fold or real-label fleet (several calendar-year folds): every fleet used so far -
    PVDAQ 9069 (all inverters / years, 2016 + 2021 roots, new inverters), PVDAQ 2107 with outage labels,
    SolarEdge, Hill of Towie 2016-2024, CARE B/C, synthetic."""
    J = _jpv.Fold
    tasks: list[dict[str, Any]] = []
    for f in _jpv.design_folds():
        if f.fleet in ("p9069", "se"):
            tasks.append({"kind": "jpv", "fold": f.__dict__, "seed": 0})
        elif f.fleet == "syn":
            tasks += [{"kind": "jpv", "fold": f.__dict__, "seed": s} for s in range(3)]
    for y in (2018, 2019, 2020):
        f = J("ho", str(y), "2017-01-01", f"{y}-01-01", f"{y}-12-31", share=0.04)
        tasks.append({"kind": "jpv", "fold": f.__dict__, "seed": 0})
    for name, last in (("2107", None), ("hot_ho", "2019-12-31"), ("hot_design", None), ("care_b1", None),
                       ("care_c1", None)):  # fmt: skip
        tasks.append({"kind": "real", "name": name, "last": last})
    return tasks


def build_folds(task: dict[str, Any]) -> list[Fold]:
    if task["kind"] == "jpv":
        return [jpv_fold(_jpv.Fold(**task["fold"]), task["seed"])]
    return real_folds(task["name"], task["last"])


# ─── Context and scoring ──────────────────────────────────────────────────────


@dataclass
class Ctx:
    hist: pd.DataFrame
    mon: pd.DataFrame
    units: list[str]
    obs: pd.DataFrame
    unit_years: float
    ey: pd.DataFrame
    """Episodes of monitored units (all, for false classification)."""
    scored: pd.DataFrame
    """Episodes with onset in the monitored window."""
    months: list[str]
    unit_years_by_month: np.ndarray


def context(fold: Fold) -> Ctx:
    if "ctx" in fold._ctx:
        return fold._ctx["ctx"]
    X = fold.X
    hist, mon = X.loc[X.index < fold.hist_end], X.loc[X.index >= fold.hist_end]
    nh = hist["Values"].notna().sum()
    units = [str(u) for u in nh.index[nh >= 30]]
    obs = mon["Values"][units].notna()
    ep = fold.episodes
    ey = ep[ep["unit"].isin(units)].reset_index(drop=True)
    scored = ey[(ey["onset"] >= fold.hist_end) & (ey["onset"] <= X.index[-1])].reset_index(drop=True)
    key = obs.index.to_period("M")
    by = obs.sum(axis=1).groupby(key).sum() / DAYS_PER_YEAR
    c = Ctx(hist, mon, units, obs, float(obs.to_numpy().sum() / DAYS_PER_YEAR), ey, scored,
            [str(m) for m in by.index], by.to_numpy())  # fmt: skip
    fold._ctx["ctx"] = c
    return c


def _within(day: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return ((day[:, None] >= lo) & (day[:, None] <= hi)).any(axis=1) if len(lo) else np.zeros(len(day), dtype=bool)


def score_tickets(tickets: pd.DataFrame, fold: Fold, ctx: Ctx, full: bool = False) -> dict[str, Any]:
    """Counts of one ticket table on the monitored window (units of ``ctx``): openings, false openings (event
    level), episode detection delays. ``full`` adds by-month false counts."""
    tk = tickets[tickets["unit"].isin(ctx.units)]
    tk = tk[(tk["open"] >= fold.hist_end) & (tk["open"] <= fold.X.index[-1])].reset_index(drop=True)
    g = pd.Timedelta(days=GRACE)
    false = np.ones(len(tk), dtype=bool)
    in_exempt = np.zeros(len(tk), dtype=bool)
    ex = fold.exempt
    byu = {u: grp for u, grp in tk.groupby("unit")}
    for u, grp in byu.items():
        idx = grp.index.to_numpy()
        mine = ctx.ey[ctx.ey["unit"] == u]
        opens = grp["open"].to_numpy()
        if len(mine):
            on, en = mine["onset"].to_numpy(), (mine["end"] + g).to_numpy()
            false[idx] = ~_within(opens, on, en)
        if ex is not None and u in ex.columns:
            cs = ex[u].to_numpy().cumsum()
            pos_o = ex.index.get_indexer(grp["open"], method="bfill")
            pos_c = ex.index.get_indexer(grp["close"], method="ffill")
            before = np.where(pos_o > 0, cs[np.maximum(pos_o - 1, 0)], 0)
            ok = (pos_o >= 0) & (pos_c >= 0)
            in_exempt[idx] = ok & (cs[np.maximum(pos_c, 0)] - before > 0)
    det = np.full(len(ctx.scored), -1, dtype=int)
    for k, (u, on, en) in enumerate(ctx.scored[["unit", "onset", "end"]].itertuples(index=False)):
        grp = byu.get(u)
        if grp is None:
            continue
        o = grp["open"]
        hit = o[(o >= on) & (o <= en + g)]
        if len(hit):
            det[k] = int((hit.min() - on).days)
    out: dict[str, Any] = {
        "n_open": len(tk), "n_false": int(false.sum()), "n_false_exempt": int((false & ~in_exempt).sum()),
        "n_episodes": len(det), "n_detected": int((det >= 0).sum()), "ttd": [int(d) for d in det],
        "unit_years": ctx.unit_years,
    }  # fmt: skip
    if full:
        month = pd.PeriodIndex(tk["open"], freq="M").astype(str)
        fm = pd.Series(false, index=month).groupby(level=0).sum()
        om = pd.Series(1, index=month).groupby(level=0).sum()
        out["false_by_month"] = [int(fm.get(m, 0)) for m in ctx.months]
        out["open_by_month"] = [int(om.get(m, 0)) for m in ctx.months]
        out["unit_years_by_month"] = [float(v) for v in ctx.unit_years_by_month]
        out["months"] = ctx.months
    return out


def rates(s: dict[str, Any]) -> dict[str, float]:
    uy = s["unit_years"]
    return {"total_rate": s["n_open"] / uy, "false_rate": s["n_false"] / uy,
            "false_rate_exempt": s["n_false_exempt"] / uy,
            "recall": s["n_detected"] / s["n_episodes"] if s["n_episodes"] else float("nan")}  # fmt: skip


def score_full(alarms: pd.DataFrame, tickets: pd.DataFrame, fold: Fold, ctx: Ctx) -> dict[str, Any]:
    """``score_tickets(full)`` plus Xu's FAR / MAR / AAD, episode P/R/F1 (ticket_metrics definitions), EWR and the
    median / P90 time to detect."""
    s = score_tickets(tickets, fold, ctx, full=True)
    tk = tickets[tickets["unit"].isin(ctx.units)]
    tk = tk[(tk["open"] >= fold.hist_end)].reset_index(drop=True)
    sub = alarms[[u for u in ctx.units if u in alarms.columns]]
    obs = ctx.obs[sub.columns]
    eps_sc = ctx.scored[["unit", "cls", "depth", "onset", "end"]]
    am = alarm_metrics(sub.astype(bool), ctx.ey[list(eps_sc.columns)], grace=GRACE, monitor_start=fold.hist_end,
                       observed=obs.reindex(sub.index).fillna(False))  # fmt: skip
    lost = fold.lost.loc[fold.lost.index >= fold.hist_end]
    tm = ticket_metrics(tk, ctx.ey[list(eps_sc.columns)], lost, n_unit_months=ctx.unit_years * 12,
                        lag=LAG, grace=GRACE, monitor_start=fold.hist_end)  # fmt: skip
    det = np.asarray(s["ttd"])
    d = det[det >= 0]
    n_true = s["n_open"] - s["n_false"]
    prec = n_true / s["n_open"] if s["n_open"] else float("nan")
    rec = s["n_detected"] / s["n_episodes"] if s["n_episodes"] else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else float("nan")
    s |= {
        "far_day": am["far"], "mar": am["mar"], "aad": am["aad"], "n_normal": am["n_normal"],
        "precision": prec, "recall": rec, "f1": f1, "ewr": tm["ewr"],
        "ttd_median": float(np.median(d)) if len(d) else float("nan"),
        "ttd_p90": float(np.percentile(d, 90)) if len(d) else float("nan"),
        "alarm_day_share": float(sub.to_numpy()[obs.reindex(sub.index).fillna(False).to_numpy()].mean()),
    }  # fmt: skip
    return s


# ─── Statistics ───────────────────────────────────────────────────────────────


def conformal_window(eps: float, n_units: int) -> int:
    """conformal_rank's pool days (``jreal_core`` rule): the pool holds >= 2 / r* scores."""
    return max(30, int(np.ceil(2.0 / (r_star(eps) * max(n_units, 1)))))


_en = _sibling("jam_engine")
alpha_of, Amr, amr_from_key = _en.alpha_of, _en.Amr, _en.amr_from_key


def _residual_matrix(fold: Fold) -> tuple[pd.DataFrame, int, float]:
    """Centred peer residual of monitored units on history + monitored rows, history rows, scale floor (cached)."""
    from anomalydetection.peer import SCALE_FLOOR, _residuals, _robust_sigma

    if "resid" not in fold._ctx:
        c = context(fold)
        r_hist, r_mon = _residuals(c.hist, c.mon, "Values", fold.groups, True, True)  # type: ignore[arg-type]
        r = pd.concat([r_hist, r_mon])[c.units]
        floor = float(SCALE_FLOOR * np.nanmedian(_robust_sigma(r_hist[c.units]).to_numpy(dtype=float)))
        fold._ctx["resid"] = (r, len(r_hist), floor)
    return fold._ctx["resid"]


def amr_e(fold: Fold, spec: Any, xs: bool | None = None) -> np.ndarray:
    """Innovations (or their cross-sectional robust z) of a model on the full rows; cached per (family, horizon)."""
    r, _, floor = _residual_matrix(fold)
    key = ("e", spec.family, spec.horizon)
    if key not in fold._ctx:
        fold._ctx[key] = _en.innovations(r.to_numpy(dtype=float), spec, floor)
    use_xs = spec.xs if xs is None else xs
    if not use_xs:
        return fold._ctx[key]
    kx = ("exs", spec.family, spec.horizon)
    if kx not in fold._ctx:
        fold._ctx[kx] = _en.apply_xs(fold._ctx[key])
    return fold._ctx[kx]


def amr_run(fold: Fold, spec: Any, eps: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """(alarms on the monitored rows, tickets on all rows, info) of an adaptive-model + fixed-rule detector."""
    r, H, floor = _residual_matrix(fold)
    alpha, resolvable = alpha_of(eps, spec.n, spec.m)
    k = _en.k_of_alpha(alpha)
    if spec.freeze:
        out = _en.run_amr_freeze(r.to_numpy(dtype=float), spec, floor, k)
    else:
        out = _en.run_rule(amr_e(fold, spec), k, spec.n, spec.m)
    full = pd.DataFrame(out, index=r.index, columns=r.columns)
    return full.iloc[H:], tickets_from_alarms(full)[TICKET_COLUMNS], {"alpha": alpha, "resolvable": resolvable}


def rq_counts(fold: Fold, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Per unit-day: the number of valid residuals strictly below today's among the unit's last ``window`` rows, and
    the number of valid residuals in that window (history + monitored rows; the window excludes today). Cached."""
    key = ("rq", window)
    if key not in fold._ctx:
        r, _, _ = _residual_matrix(fold)
        x = r.to_numpy(dtype=float)
        T, N = x.shape
        c = np.zeros((T, N))
        nv = np.zeros((T, N))
        valid = ~np.isnan(x)
        for t in range(1, T):
            lo = max(0, t - window)
            with np.errstate(invalid="ignore"):
                c[t] = (x[lo:t] < x[t]).sum(axis=0)
            nv[t] = valid[lo:t].sum(axis=0)
        fold._ctx[key] = (c, nv)
    return fold._ctx[key]


RQ_MIN_VALID = 30
"""rolling_quantile: valid past values needed in the window for a limit (below it the state holds, no alarm)."""
RQ_MIN_FRAC = 0.8
"""Post-hoc correction (jam.md erratum): with the low-energy gate masking about 12 % of unit-days, a 30-row window is
fully valid on only 3-8 % of unit-days, so ``RQ_MIN_VALID`` = 30 left RQ-30 mostly switched off. The requirement is now
min(RQ_MIN_VALID, ceil(RQ_MIN_FRAC x window)): 24 for window 30, unchanged (30) for windows 90 and 365."""


def rq_min_valid(window: int) -> int:
    return min(RQ_MIN_VALID, int(np.ceil(RQ_MIN_FRAC * window)))


def rq_run(
    fold: Fold, window: int, eps: float, n: int, m: int, alpha: float | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Rolling empirical-quantile limit per unit (Abdulwahab 2026's RQ-W, one-sided): the limit is the E-th smallest of the  # noqa: E501
    unit's last ``window`` rows' residuals, E = max(1, round(n_valid alpha)); alarm rule = the adaptive detector's
    (n consecutive exceedances, m clear days), alpha = ``alpha_of(eps, n, m)``. Adaptive limit, level fixed in advance."""  # noqa: E501
    r, H, _ = _residual_matrix(fold)
    c, nv = rq_counts(fold, window)
    resolvable = True
    if alpha is None:
        alpha, resolvable = alpha_of(eps, n, m)
    e_rank = np.maximum(1, np.rint(nv * alpha))  # numpy rounds half to even
    z = np.where(nv >= rq_min_valid(window), np.where(c < e_rank, -1.0, 1.0), np.nan)
    z[np.isnan(r.to_numpy(dtype=float))] = np.nan
    out = _en.run_rule(z, 0.5, n, m)
    full = pd.DataFrame(out, index=r.index, columns=r.columns)
    return full.iloc[H:], tickets_from_alarms(full)[TICKET_COLUMNS], {"alpha": alpha, "resolvable": resolvable}


def safeband_alone(fold: Fold, q: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """safeband per unit alone (d5sb ``alone``): alarm on its own deficit-side flag at quantile q, n = 1, off = 1."""
    key = ("sbq", q)
    if key not in fold._ctx:
        r, H, floor = _residual_matrix(fold)
        x = r.to_numpy(dtype=float)
        eng = _en.SbEngine(x.shape[1], 30, floor, q=q)
        out = np.zeros(x.shape, dtype=bool)
        allow = np.ones(x.shape[1], dtype=bool)
        for t in range(len(x)):
            valid = ~np.isnan(x[t])
            e = eng.predict(x[t], valid)
            out[t] = eng.flag & (e < 0)
            eng.learn(x[t], valid, allow)
        full = pd.DataFrame(out, index=r.index, columns=r.columns)
        fold._ctx[key] = (full.iloc[H:], tickets_from_alarms(full)[TICKET_COLUMNS])
    return fold._ctx[key]


def scores(fold: Fold, stat: str, eps: float) -> FleetScore:
    """Plug-in statistic of a fold (history rows, monitored rows), restricted to monitored units. Cached."""
    c = context(fold)
    n = len(c.units)
    key = (stat, conformal_window(eps, n) if stat == "conformal_rank" else 0)
    if key in fold._ctx:
        fs0 = fold._ctx[key]
        if stat == "daily_z":  # eps-independent except default_cut (gaussian_cut of the budget)
            cut = float(gaussian_cut(budget_of(eps)))
            return FleetScore(statistic=fs0.statistic, history=fs0.history, monitor=fs0.monitor, default_cut=cut,
                              n=fs0.n, off_delay=fs0.off_delay)  # fmt: skip
        return fs0
    if stat.startswith("amr_"):  # "amr_sb30" / "amr_fast60": the model's innovations, cross-sectional robust z
        fam, hor = ("sb", int(stat[6:])) if stat.startswith("amr_sb") else ("fast", int(stat[8:]))
        r, H, _ = _residual_matrix(fold)
        z = pd.DataFrame(amr_e(fold, Amr(fam, hor, xs=True)), index=r.index, columns=r.columns)
        fs = FleetScore(statistic="daily_z", history=z.iloc[:H], monitor=z.iloc[H:], default_cut=3.0, n=3, off_delay=7)
    else:
        kw: dict[str, Any] = {"groups": fold.groups}
        if stat == "conformal_rank":
            kw["window"] = key[1]
        fs = fleet_score(fold.X, stat, fold.hist_end, budget=budget_of(eps), **kw)  # type: ignore[arg-type]
    fs = FleetScore(statistic=fs.statistic, history=fs.history[c.units], monitor=fs.monitor[c.units],
                    default_cut=fs.default_cut, n=fs.n, off_delay=fs.off_delay)  # fmt: skip
    fold._ctx[key] = fs
    return fs


# ─── Controller grid ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Cfg:
    saturation: str = "block"
    gain: float = 0.5
    k_min: float = 2.0
    k_max: float = 8.0
    n: int = 3
    off_delay: int = 7

    @property
    def key(self) -> str:
        return f"{self.saturation}|g{self.gain:g}|kmin{self.k_min:g}|kmax{self.k_max:g}|n{self.n}|od{self.off_delay}"

    @property
    def complexity(self) -> int:
        """Simplicity rank for ties: block < project < deep, then the defaults' distance (ties go to the simpler)."""
        return {"block": 0, "project": 1, "deep": 2}[self.saturation]

    def as_dict(self) -> dict[str, Any]:
        return {"saturation": self.saturation, "gain": self.gain, "k_min": self.k_min, "k_max": self.k_max,
                "n": self.n, "off_delay": self.off_delay}  # fmt: skip


def cfg_from_key(key: str) -> Cfg:
    sat, g, kmin, kmax, n, od = key.split("|")
    return Cfg(sat, float(g[1:]), float(kmin[4:]), float(kmax[4:]), int(n[1:]), int(od[2:]))


def grid() -> list[Cfg]:
    """96 configurations: saturation x gain x k_min x k_max x n x off_delay (pre-registered grid)."""
    return [Cfg(s, g, kmin, kmax, n, od)
            for s in ("block", "deep", "project") for g in (0.5, 1.0) for kmin in (1.0, 2.0)
            for kmax in (5.0, 8.0) for n in (2, 3) for od in (3, 7)]  # fmt: skip


def reachable(fs: FleetScore, eps: float, cfg: Cfg) -> tuple[bool, float]:
    """Label-free: the fixed cut k_min opens at least r* per unit-day on the history (block semantics)."""
    zh = fs.history.to_numpy(dtype=float)
    if int((~np.isnan(zh)).any(axis=1).sum()) < 30:
        return False, float("nan")
    rep = _loop(zh, budget_of(eps), cfg.k_min, cfg.k_min, cfg.k_max, 1.0, cfg.n, cfg.off_delay, fixed=True)[2]
    rate = rep.n_open / rep.exposure if rep.exposure else float("nan")
    return bool(rate >= r_star(eps)), float(rate * DAYS_PER_YEAR)


def run_controller(fs: FleetScore, eps: float, cfg: Cfg):
    return ticket_controller(
        fs.monitor, budget_of(eps), saturation=cfg.saturation, gain=cfg.gain, k0=3.0, k_min=cfg.k_min,
        k_max=cfg.k_max, n=cfg.n, off_delay=cfg.off_delay, warm_history=fs.history,
    )  # fmt: skip


# ─── Native and online baselines ──────────────────────────────────────────────

NATIVE = ("leloux_pub", "leloux_gauss", "skomedal_pub", "skomedal_eps", "cosmo", "cosmo_std", "farouq_730",
          "farouq_exp", "safeband_pub", "safeband_eps")  # fmt: skip
ONLINE = ("aci", "conformal_pid", "shin_cfar", "martinez_gil", "bridges_threshold")
FAROUQ_WINDOW = 730


class Sk:
    """Skomedal Phase I once per fold."""

    def __init__(self, fold: Fold, groups: str) -> None:
        c = context(fold)
        self.spec = _sk.SkomedalSpec()
        self.u = _sk._prepare(c.hist, c.mon, self.spec, groups, True)  # type: ignore[arg-type]
        self.cache: dict[Any, dict[str, Any]] = {}

    def alarms(self, budget: float | None, mult: float = 1.0) -> pd.DataFrame:
        if not self.u.monitored.any():
            return pd.DataFrame(False, index=self.u.z_mon.index, columns=self.u.z_mon.columns)
        if budget not in self.cache:
            self.cache[budget] = _sk._calibrate(self.u, self.spec, budget)
        cal = dict(self.cache[budget])
        cal["h"] = cal["h"] * mult
        return _sk.skomedal_alarms(self.u, cal, self.spec)


def as_tickets(alarms: pd.DataFrame) -> pd.DataFrame:
    return tickets_from_alarms(alarms.astype(bool))[TICKET_COLUMNS]


def native(fold: Fold, name: str, eps: float, knob: float | None = None, sk: Sk | None = None):
    """(alarms, tickets) of a native open-loop baseline at its published calibration (knob None) or with its knob.

    Knobs (more = more alarms is NOT assumed; see ``NATIVE_KNOB``): leloux cut k, cosmo cut k, farouq level
    (per-test epsilon), skomedal h multiplier, safeband quantile q."""
    c = context(fold)
    B = budget_of(eps)
    if name.startswith("leloux"):
        z = scores(fold, "leloux", eps).monitor
        cut = 3.0 if name == "leloux_pub" and knob is None else (gaussian_cut(B) if knob is None else knob)
        res = open_loop(z, B, cut=cut, n=1, off_delay=1)
        return res.alarms, res.tickets[TICKET_COLUMNS]
    if name.startswith("cosmo"):
        a = _b.cosmo_z(c.hist, c.mon, threshold=knob, budget=B, standardise=name == "cosmo_std", groups=fold.groups)
        a = a[c.units]
        return a, as_tickets(a)
    if name.startswith("farouq"):
        fs = scores(fold, "leloux", eps)
        window = FAROUQ_WINDOW if name == "farouq_730" else None
        pk = ("farouq_p", window)
        if pk not in fold._ctx:
            fold._ctx[pk] = farouq_pvalues(fs.monitor, window=window, warm_history=fs.history)
        p = fold._ctx[pk].to_numpy()
        level = r_star(eps) if knob is None else knob
        u = np.where(p <= level, -1.0, np.where(np.isnan(p), np.nan, 1.0))
        out, _ = _tickets(u, 0.5, 1, 1, lambda *_: 0.5)
        a = pd.DataFrame(out, index=fs.monitor.index, columns=fs.monitor.columns)
        return a, as_tickets(a)
    if name.startswith("skomedal"):
        assert sk is not None
        a = sk.alarms(None if name == "skomedal_pub" else B, 1.0 if knob is None else knob)
        a = a.reindex(columns=c.units, fill_value=False)
        return a, as_tickets(a)
    if name.startswith("safeband"):
        q = (1 - r_star(eps)) if name == "safeband_eps" else _en.SB_Q
        return safeband_alone(fold, q if knob is None else knob)
    raise ValueError(name)


def online(fold: Fold, name: str, eps: float, stat: str, cfg: Cfg, target_budget: float | None = None):
    """An online controller on a plug-in statistic, with the frozen controller's ticket logic (n, off_delay)."""
    fs = scores(fold, stat, eps)
    B = budget_of(eps) if target_budget is None else target_budget
    kw = {"n": cfg.n, "off_delay": cfg.off_delay}
    z = fs.monitor
    if name == "aci":
        res = aci(z, B, **kw)
    elif name == "conformal_pid":
        res = conformal_pid(z, B, **kw)
    elif name == "shin_cfar":
        res = shin_cfar(z, B, **kw)
    elif name == "martinez_gil":
        res = martinez_gil(z, B, warm_history=fs.history, **kw)
    elif name == "bridges_threshold":
        res = bridges_threshold(z, B, warm_history=fs.history, **kw)
    else:
        raise ValueError(name)
    return res


def run_controller_budget(fold: Fold, stat: str, eps: float, cfg: Cfg, budget: float):
    """``ticket_controller`` at an explicit budget B (matching knob); the statistic is the one of epsilon."""
    fs = scores(fold, stat, eps)
    return ticket_controller(
        fs.monitor, budget, saturation=cfg.saturation, gain=cfg.gain, k0=3.0, k_min=cfg.k_min,
        k_max=cfg.k_max, n=cfg.n, off_delay=cfg.off_delay, warm_history=fs.history,
    )  # fmt: skip


# ─── Matching ─────────────────────────────────────────────────────────────────


def match_count(make: Callable[[float], Any], target: int, lo: float, hi: float, increasing: bool, log: bool = False,
                iters: int = 22) -> tuple[float, Any, int]:  # fmt: skip
    """Knob whose opening count is the smallest >= ``target`` (conservative for the baseline: it never gets fewer
    openings than the controller); if no knob reaches it, the largest count. Bisection on [lo, hi]; ``make(x)`` returns
    an object with ``.tickets`` (a (alarms, tickets) tuple or ControllerResult); label-free."""

    def tickets_of(r: Any) -> pd.DataFrame:
        return r[1] if isinstance(r, tuple) else r.tickets

    tr = np.log if log else (lambda v: v)
    inv = np.exp if log else (lambda v: v)
    cache: dict[float, tuple[Any, int]] = {}

    def f(y: float) -> int:
        x = float(inv(y))
        if x not in cache:
            r = make(x)
            cache[x] = (r, len(tickets_of(r)))
        return cache[x][1]

    a, b = float(tr(lo)), float(tr(hi))
    na, nb = f(a), f(b)
    top = b if increasing else a
    if max(na, nb) < target:
        x = float(inv(top))
        return x, cache[x][0], cache[x][1]
    for _ in range(iters):
        m = 0.5 * (a + b)
        nm = f(m)
        if (nm >= target) == increasing:
            b = m
        else:
            a = m
    ok = [(n, x) for x, (_, n) in cache.items() if n >= target]
    n, x = min(ok)
    return x, cache[x][0], n


def paired_bootstrap(det_a: np.ndarray, det_b: np.ndarray, units: np.ndarray, n_boot: int = 2000, seed: int = 0
                     ) -> tuple[float, float, float]:  # fmt: skip
    """recall(a) - recall(b) with the 95 % percentile interval; resamples whole units (blocks) with replacement."""
    a, b = (det_a >= 0).astype(float), (det_b >= 0).astype(float)
    uniq = np.unique(units)
    idx = {u: np.flatnonzero(units == u) for u in uniq}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[u] for u in pick])
        diffs[i] = a[rows].mean() - b[rows].mean()
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def block_bootstrap_rate(counts: pd.Series, unit_years: pd.Series, n_boot: int = 2000, seed: int = 0
                         ) -> tuple[float, float, float]:  # fmt: skip
    """Rate (events per unit-year) with a 95 % interval from resampling units (blocks)."""
    c, y = counts.to_numpy(float), unit_years.to_numpy(float)
    rng = np.random.default_rng(seed)
    n = len(c)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n, n)
        draws[i] = c[pick].sum() / max(y[pick].sum(), 1e-12)
    return float(c.sum() / y.sum()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def per_unit_counts(tickets: pd.DataFrame, fold: Fold, ctx: Ctx) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(openings, false openings, unit-years) per monitored unit, for unit-blocked rate intervals."""
    s_all = tickets[tickets["unit"].isin(ctx.units)]
    s_all = s_all[(s_all["open"] >= fold.hist_end) & (s_all["open"] <= fold.X.index[-1])].reset_index(drop=True)
    g = pd.Timedelta(days=GRACE)
    false = np.ones(len(s_all), dtype=bool)
    for u, grp in s_all.groupby("unit"):
        mine = ctx.ey[ctx.ey["unit"] == u]
        if len(mine):
            false[grp.index.to_numpy()] = ~_within(grp["open"].to_numpy(), mine["onset"].to_numpy(),
                                                   (mine["end"] + g).to_numpy())  # fmt: skip
    opens = s_all.groupby("unit").size().reindex(ctx.units, fill_value=0)
    fals = pd.Series(false, index=s_all["unit"]).groupby(level=0).sum().reindex(ctx.units, fill_value=0)
    uy = ctx.obs.sum() / DAYS_PER_YEAR
    return opens, fals, uy


def wilson_share(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


_ = norm  # scipy kept for downstream summaries


# ─── Held-out fleets (loaded only by the pre-registered jam_eval / jam_mask runs) ───────────────────────────────


def cubico_exempt(farm: str, index: pd.DatetimeIndex, units: pd.Index) -> pd.DataFrame:
    """Unit-days (+- GRACE) of unlabelled stops: any Stop row of the status log with a logged end, merged per turbine
    across gaps <= 1 h, runs >= 24 h, of every IEC category (labelled forced outages are episodes anyway, so a ticket
    on them is true before exemption is looked at). The pre-registered rule for Penmanshiel / Kelmarsh."""
    from anomalydetection.datasets import CUBICO_FARMS, _cubico_parts, _cubico_stops

    status = _cubico_parts(DATA, farm, "status", None)
    prefix = CUBICO_FARMS[farm]
    cats = sorted(status.loc[status["Status"] == "Stop", "IEC category"].dropna().unique())
    stops = pd.concat([_cubico_stops(status, prefix, c, ()) for c in cats], ignore_index=True)
    out = pd.DataFrame(False, index=index, columns=units)
    gap, need = pd.Timedelta(hours=1), pd.Timedelta(hours=24)
    for unit, grp in stops.sort_values(["unit", "start"]).groupby("unit"):
        if unit not in out.columns:
            continue
        runs: list[list[pd.Timestamp]] = []
        for s, e in zip(grp["start"], grp["end"], strict=True):
            if runs and s - runs[-1][1] <= gap:
                runs[-1][1] = max(runs[-1][1], e)
            else:
                runs.append([s, e])
        for s, e in runs:
            if e - s >= need:
                lo = s.tz_localize(None).normalize() if s.tzinfo else s.normalize()
                hi = (e - pd.Timedelta(seconds=1)).tz_localize(None).normalize() if e.tzinfo else e.normalize()
                out.loc[lo - pd.Timedelta(days=GRACE) : hi + pd.Timedelta(days=GRACE), unit] = True
    return out


def heldout_fold(name: str) -> Fold:
    """The pre-registered held-out fleets: history = the first year (Kelmarsh: after the Jan-Apr 2016 burn-in)."""
    from anomalydetection.datasets import cubico_fault_labels, pvdaq_fleet_outage_labels

    if name.startswith("test_"):  # smoke tests on a design fold (never a held-out fleet)
        return jpv_fold(_jpv.Fold("p9069", "2019", "2017-01-01", "2019-01-01", "2019-12-31", share=0.08))
    if name in ("7333", "9068"):
        rl = pvdaq_fleet_outage_labels(name, root=DATA)  # type: ignore[arg-type]
        X, last = rl.X, rl.X.index[-1]
        hist_end = X.index[0] + pd.DateOffset(years=1)
        return _slice(name, "heldout", X, rl.episodes, rl.lost_energy, hist_end, last, "string", None, "heldout")
    if name in ("penmanshiel", "kelmarsh"):
        rl = cubico_fault_labels(name, root=DATA)  # type: ignore[arg-type]
        X = rl.X
        start = pd.Timestamp("2016-05-01") if name == "kelmarsh" else X.index[0]
        last = pd.Timestamp("2023-12-31") if name == "penmanshiel" else X.index[-1]
        X = X.loc[X.index >= start]
        ep = rl.episodes[rl.episodes["onset"] >= start]
        hist_end = start + pd.DateOffset(years=1)
        ex = cubico_exempt(name, X.index, X["Values"].columns)  # type: ignore[arg-type]
        return _slice(name, "heldout", X, ep, rl.lost_energy, hist_end, last, "string", ex, "heldout")
    raise ValueError(name)
