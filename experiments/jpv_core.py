"""Shared code of the journal-decision PV evaluation (``jpv_*`` runs): fleets, scenarios, scoring, methods.

Not an experiment (no TOML). Runs: ``jpv_design`` (walk-forward grid of ``fleetmon.fleet_monitor`` on the DESIGN
fleets), ``jpv_heldout`` (frozen configuration vs. the label-free baselines on the fresh PVDAQ 9069 inverters).
Protocol (binding): ``experiments/jpv_preregistration.md``; criteria: ``research/JOURNAL_DECISION.md`` (J1, J2, J4).

Fleets and folds (``Fold``): a fold = a frame [hist_start, mon_end], history = rows before ``mon_start``, monitored =
the rest; strictly causal forward pass (day t uses rows <= t).

- ``p9069``: PVDAQ 9069 original 239 strings (2016-2018 root + 2019-2020 default root + 2021-2022-07 root, one
  continuous daily series), groups = combiner; rolling origin, monitor one calendar year (the last fold 2021-01..
  2022-07), history <= 2 years.
- ``p2107``: PVDAQ 2107, 24 inverters, one group, monitor 2019..2025, history <= 2 years.
- ``se``: SolarEdge (156 modules, 2021-06..2022-02, yoy undefined: < 1 year), history = first 60 days (E12 split).
- ``syn``: E12 H1 (heterogeneity 0.5, noise ramp x20), groups = fleet, history = first 60 days.
- ``ho``: held-out fresh PVDAQ 9069 inverters (2017-2020), strings with >= 50 % valid days, history 2017.

Scenarios on a fold (E12 protocol, ``fleet_harness._pvdaq``): the fixed label-free rule ``_pvdaq_events`` finds the real
events of the frame; those unit-days are set to NaN (SolarEdge / synthetic: nothing to mask); then
(``std``) ``episodes.inject_pv_episodes`` (faulty share ``share``) or (``stress``) ``episodes.inject_stress_episodes``
with counts scaled to the fleet (ramp = long = round(0.02 N), seasonal = round(0.03 N), at least 1 each). The seasonal
pattern units are recovered from the injected clean copy (they are the units whose energy the pattern lowers) and every
ticket on them is false by construction (counted separately, J4).

Scoring: ``episodes.ticket_metrics`` (lag 2 d, grace 2 d) on the monitored days; exposure = observed unit-days of the
monitored window; tickets total = true + false. Per-episode strict detection / recovered share / TTD for the bootstrap.
"""

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from anomalydetection import fleetmon as fm
from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.datasets import load_pvdaq_2107, load_pvdaq_9069
from anomalydetection.episodes import (
    DAYS_PER_MONTH,
    TICKET_COLUMNS,
    inject_pv_episodes,
    inject_stress_episodes,
    ticket_metrics,
    tickets_from_alarms,
)
from anomalydetection.peer import PEER_METHODS, peer_residuals, rule_xy_tickets

ROOT = Path(__file__).resolve().parents[1]
SE_JSON = ROOT / "data" / "se_daily.json"
DATA = ROOT / "data" / "external"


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
_rr = _sibling("rate_loop_variants")
_sk = _sibling("skomedal_port")

LAG = 2
GRACE = 2
PVSPEC = _e12.PvdaqFleet(name="jpv", role="design", system="9069", protocol="injected")
"""Settings of the real-event masking rule (E12 H2: zero_share 0.01, low_ratio 0.8, low_days 14)."""
MIN_VALID = 0.5


@dataclass(frozen=True)
class Fold:
    fleet: str
    name: str
    hist_start: str
    mon_start: str
    mon_end: str
    groups: Literal["string", "fleet"] = "string"
    share: float = 0.04


def design_folds() -> list[Fold]:
    folds: list[Fold] = []
    for year, hs in ((2017, "2016-01-01"), (2018, "2016-01-01"), (2019, "2017-01-01"), (2020, "2018-01-01")):
        folds.append(
            Fold("p9069", str(year), hs, f"{year}-01-01", f"{year}-12-31", share=0.08 if year != 2019 else 0.08)
        )
    folds.append(Fold("p9069", "2021", "2019-01-01", "2021-01-01", "2022-07-31", share=0.08))
    for year in range(2019, 2026):
        hs = max(pd.Timestamp("2017-11-01"), pd.Timestamp(f"{year}-01-01") - pd.DateOffset(years=2))  # ty: ignore[unsupported-operator]
        folds.append(Fold("p2107", str(year), str(hs.date()), f"{year}-01-01", f"{year}-12-31", share=0.08))
    folds.append(Fold("se", "all", "2021-06-17", "", "2022-02-16", share=0.04))
    folds.append(Fold("syn", "all", "", "", "", groups="fleet", share=0.04))
    return folds


HELDOUT = Fold("ho", "2018-2020", "2017-01-01", "2018-01-01", "2020-12-31", share=0.04)


# ─── Data ─────────────────────────────────────────────────────────────────────


def _strip(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if X.index.tz is not None:  # ty: ignore[unresolved-attribute]
        X.index = X.index.tz_localize(None)  # ty: ignore[unresolved-attribute]
    return X


def base_frame(fleet: str) -> pd.DataFrame:
    """Values-only frame of a PV fleet (time x ("Values", unit))."""
    if fleet == "p9069":
        parts = [
            load_pvdaq_9069(root=DATA / "heldout_9069_2016"),
            load_pvdaq_9069(),
            load_pvdaq_9069(root=DATA / "heldout_9069_2021"),
        ]
        v = pd.concat([p["Values"] for p in parts]).sort_index()
        if v.index.has_duplicates:
            raise RuntimeError("overlapping 9069 roots")
        last = v.dropna(how="all").index.max()
        v = v.loc[:last]
    elif fleet == "p2107":
        v = load_pvdaq_2107()["Values"]
    elif fleet == "ho":
        v = load_pvdaq_9069(root=DATA / "heldout_9069_newinv")["Values"]
    elif fleet == "se":
        v = json_to_df(str(SE_JSON))["Values"]
    else:
        raise ValueError(fleet)
    return _strip(pd.concat({"Values": v}, axis=1))


@dataclass
class Case:
    X: pd.DataFrame
    lost: pd.DataFrame
    episodes: pd.DataFrame
    ms: pd.Timestamp
    groups: str
    seasonal: set[str] = field(default_factory=set)
    n_masked: int = 0


_BASE: dict[str, pd.DataFrame] = {}


def _base(fleet: str) -> pd.DataFrame:
    if fleet not in _BASE:
        _BASE[fleet] = base_frame(fleet)
    return _BASE[fleet]


def _seasonal_units(clean: pd.DataFrame, energy: pd.DataFrame) -> set[str]:
    ratio = clean["Values"] / energy.where(energy > 0)
    return {str(u) for u in ratio.columns[((ratio < 0.999).any()).to_numpy()]}


def build_case(fold: Fold, scenario: Literal["std", "stress"], seed: int) -> Case:
    if fold.fleet == "syn":
        if scenario != "std":
            raise ValueError("synthetic fleet: std only")
        spec = _e12.SyntheticFleet(name="S", heterogeneity=0.5)
        holder = type("H", (), {"fleet": spec})()
        data = _e12._fleet(holder, seed, {})
        X = _strip(data.X)
        entries = _e12._entries(X, 60, "Values", "fleet", 3)
        ms = pd.Timestamp(str(entries.iloc[0]))
        return Case(X=X, lost=data.lost_energy.fillna(0.0), episodes=data.labels["injected"], ms=ms, groups="fleet")  # ty: ignore[invalid-argument-type]
    full = _base(fold.fleet)
    frame = full.loc[fold.hist_start : fold.mon_end] if fold.hist_start else full
    v = frame["Values"]
    keep = v.columns[(v.notna().mean() >= MIN_VALID).to_numpy()]
    v = v[keep]
    if fold.fleet == "se":
        masked = pd.concat({"Values": v}, axis=1)
        n_masked = 0
        ms = v.index[60]
    else:
        event, _ = _e12._pvdaq_events(v, PVSPEC)
        masked = pd.concat({"Values": v.mask(event)}, axis=1)
        n_masked = int(event.to_numpy().sum())
        ms = pd.Timestamp(fold.mon_start)
    N = v.shape[1]
    if scenario == "std":
        ef = inject_pv_episodes(masked, faulty_share=fold.share, seed=seed)
        seasonal: set[str] = set()
    else:
        n_rl = max(1, round(0.02 * N))
        ef = inject_stress_episodes(masked, n_ramp=n_rl, n_long=n_rl, n_seasonal=max(1, round(0.03 * N)), seed=seed)
        seasonal = _seasonal_units(ef.X_clean, masked["Values"])
    X = pd.concat({"Values": ef.X["Values"]}, axis=1)
    return Case(X=X, lost=ef.lost_energy.fillna(0.0), episodes=ef.episodes, ms=ms, groups=fold.groups,  # ty: ignore[invalid-argument-type]
                seasonal=seasonal, n_masked=n_masked)  # fmt: skip


# ─── Scoring ──────────────────────────────────────────────────────────────────


def _months(index: pd.Index) -> np.ndarray:
    return pd.DatetimeIndex(index).strftime("%Y-%m").to_numpy()


def case_exposure(case: Case) -> dict[str, Any]:
    obs = case.X["Values"].loc[case.X.index >= case.ms].notna()
    mon = _months(obs.index)
    per_day = obs.sum(axis=1)
    by = per_day.groupby(mon).sum() / DAYS_PER_MONTH
    ndays = pd.Series(1, index=obs.index).groupby(mon).sum()
    dim = pd.DatetimeIndex(obs.index.to_series().groupby(mon).first().to_numpy()).days_in_month  # ty: ignore[unresolved-attribute]
    full = (ndays.to_numpy() == dim).tolist()
    return {"unit_months": float(per_day.sum() / DAYS_PER_MONTH), "months": list(by.index),
            "um_by_month": by.to_numpy().tolist(), "month_full": full}  # fmt: skip


def scored_episodes(case: Case) -> pd.DataFrame:
    ep = case.episodes
    return ep[pd.to_datetime(ep["onset"]).dt.normalize() >= case.ms.normalize()].reset_index(drop=True)


def score(tickets: pd.DataFrame, case: Case, exposure: dict[str, Any], per_episode: bool = True) -> dict[str, Any]:
    """Counts, EWR, by-month tickets, seasonal-unit tickets, per-episode recall of one ticket table."""
    tk = tickets[TICKET_COLUMNS].reset_index(drop=True)
    tk = tk[pd.to_datetime(tk["open"]) >= case.ms].reset_index(drop=True)
    out: dict[str, Any] = {"n_tickets": len(tk), "unit_months": exposure["unit_months"]}
    opened = _months(pd.Index(tk["open"])) if len(tk) else np.array([], dtype=str)
    out["n_by_month"] = [int((opened == m).sum()) for m in exposure["months"]]
    out["n_seasonal"] = int(tk["unit"].isin(case.seasonal).sum()) if case.seasonal else 0
    eps = case.episodes
    m = ticket_metrics(tk, eps, case.lost, n_unit_months=exposure["unit_months"], lag=LAG, grace=GRACE,
                       monitor_start=case.ms)  # fmt: skip
    out["n_false"] = int(m["n_false"])
    ewr = m["ewr"]
    out["ewr"] = None if not np.isfinite(ewr) else float(ewr)
    out["n_episodes"] = int(m["n_episodes"])
    out["n_detected"] = int(m["n_detected"])
    if per_episode:
        rec, det, ttd = [], [], []
        sc = scored_episodes(case)
        for k in range(len(sc)):
            row = sc.iloc[[k]]
            unit = row["unit"].iloc[0]
            s = ticket_metrics(tk[tk["unit"] == unit], row, case.lost[[unit]], lag=LAG, grace=GRACE,
                               monitor_start=case.ms)  # fmt: skip
            e = s["ewr"]
            rec.append(round(float(e), 6) if np.isfinite(e) else 0.0)
            det.append(int(s["n_detected"] == 1))
            ttd.append(int(s["ttd_median"]) if s["n_detected"] == 1 else None)
        out |= {"ep_rec": rec, "ep_det": det, "ep_ttd": ttd}
    return out


def episode_table(case: Case) -> dict[str, list]:
    sc = scored_episodes(case)
    lost = []
    for r in sc.to_dict("records"):
        s = case.lost[r["unit"]]
        sel = (s.index >= pd.Timestamp(r["onset"])) & (s.index <= pd.Timestamp(r["end"])) & (s.index >= case.ms)
        lost.append(float(s[sel].sum()))
    return {
        "unit": [str(u) for u in sc["unit"]], "cls": [str(c) for c in sc["cls"]],
        "onset": [str(pd.Timestamp(t).date()) for t in sc["onset"]],
        "end": [str(pd.Timestamp(t).date()) for t in sc["end"]], "lost": lost,
    }  # fmt: skip


# ─── fleet_monitor with cached channel statistics (design grid) ───────────────


@dataclass(frozen=True)
class Cfg:
    scheme: Literal["split", "merge"]
    merge: Literal["evalue", "min"]
    split: tuple[float, float, float]
    k_max: float
    off_delay: int
    kappa: float = 0.5
    deep: bool = False

    @property
    def key(self) -> str:
        w = "-".join(f"{x:g}" for x in self.split)
        merge = self.merge if self.scheme == "merge" else "-"
        return f"{self.scheme}:{merge}:w{w}:k{self.k_max:g}:od{self.off_delay}:dp{int(self.deep)}"


WEIGHTS = {"eq": (1 / 3, 1 / 3, 1 / 3), "fast": (0.5, 0.25, 0.25), "noyoy": (0.5, 0.0, 0.5), "f6": (0.6, 0.2, 0.2)}


def grid() -> list[Cfg]:
    out = []
    for deep in (False, True):
        for k in (5.0, 6.0, 8.0):
            for od in (3, 7):
                for name in ("eq", "fast", "noyoy", "f6"):
                    out.append(Cfg("split", "evalue", WEIGHTS[name], k, od, deep=deep))
                for name in ("eq", "fast", "noyoy"):
                    out.append(Cfg("merge", "evalue", WEIGHTS[name], k, od, deep=deep))
                out.append(Cfg("merge", "min", WEIGHTS["eq"], k, od, deep=deep))
    return out


class Stats:
    """Channel statistics of a case at its history end, reused across configurations (same as fleet_monitor)."""

    def __init__(self, X: pd.DataFrame, ms: pd.Timestamp, groups: str) -> None:
        self.H = int((X.index < ms).sum())
        r = peer_residuals(X, "Values", groups, True)  # ty: ignore[invalid-argument-type]
        c = r - r.iloc[: self.H].median()
        self.stats = fm._channel_stats(c, self.H, fm.CHANNELS, 30, 30)
        self.mon = X.index[self.H :]
        self.units = c.columns
        self._warm: dict[tuple, float] = {}

    def tickets(self, cfg: Cfg, B: float, channels: tuple[str, ...] = fm.CHANNELS) -> pd.DataFrame:
        w = dict(zip(fm.CHANNELS, cfg.split, strict=True))
        stats = {ch: self.stats[ch] for ch in channels}
        if cfg.scheme == "merge":
            stats[fm.MERGED] = fm._merge({ch: stats[ch] for ch in channels}, w, cfg.merge, cfg.kappa)  # ty: ignore[invalid-argument-type]
            plan = {fm.MERGED: B}
        else:
            plan = {ch: w[ch] * B for ch in channels if w[ch] > 0}  # ty: ignore[invalid-argument-type]
        tables = []
        for name, b in plan.items():
            z = stats[name]
            key = (name, cfg.scheme, cfg.merge, tuple(round(x, 9) for x in cfg.split) if name == fm.MERGED else 0,
                   round(b, 9), cfg.k_max, cfg.off_delay)  # fmt: skip
            if key not in self._warm:
                self._warm[key] = fm._warm_k(z[: self.H], b, 3.0, 2.0, cfg.k_max, 3, cfg.off_delay)
            a, _, _ = fm._loop(z[self.H :], b, self._warm[key], 2.0, cfg.k_max, 0.5, 3, cfg.off_delay, deep=cfg.deep)
            alarms = pd.DataFrame(a, index=self.mon, columns=self.units)
            tables.append(tickets_from_alarms(alarms).assign(channel=name))
        t = pd.concat(tables, ignore_index=True)
        return t.sort_values(["unit", "open", "channel"], ignore_index=True)[[*TICKET_COLUMNS, "channel"]]


def monitor_kwargs(cfg: Cfg) -> dict[str, Any]:
    """``fleet_monitor`` keyword arguments of a configuration (all three channels)."""
    kw: dict[str, Any] = {"scheme": cfg.scheme, "split": tuple(cfg.split), "k_max": cfg.k_max,
                          "off_delay": cfg.off_delay, "kappa": cfg.kappa, "deep_priority": cfg.deep}  # fmt: skip
    if cfg.scheme == "merge":
        kw["merge"] = cfg.merge
    return kw


def run_fleet_monitor(case: Case, B: float, **kw: Any) -> pd.DataFrame:
    res = fm.fleet_monitor(case.X, case.ms, B, groups=case.groups, **kw)  # ty: ignore[invalid-argument-type]
    return res.tickets


# ─── Baselines ────────────────────────────────────────────────────────────────


def _count(alarms: pd.DataFrame) -> int:
    return len(tickets_from_alarms(alarms))


@dataclass
class Method:
    name: str
    default: Callable[[float], pd.DataFrame]
    """B -> tickets (label-free default)."""
    knob: Callable[[float, float], pd.DataFrame] | None
    """(B, knob) -> tickets; matched by bisection on the knob (None = not matchable)."""
    lo: float = 0.0
    hi: float = 1.0
    increasing: bool = False
    """True if more knob = more tickets."""
    log: bool = False


def _tk(alarms: pd.DataFrame) -> pd.DataFrame:
    return tickets_from_alarms(alarms)


def build_methods(case: Case, stats: Stats) -> list[Method]:
    X, ms, groups = case.X, case.ms, case.groups
    hist, mon = X.loc[X.index < ms], X.loc[X.index >= ms]
    N = X["Values"].shape[1]
    base = {"groups": groups, "feature": "Values"}
    pl, cp = PEER_METHODS["peers_leloux"], PEER_METHODS["conformal_peer"]
    methods = [
        Method(
            "rule_xy",
            lambda B: rule_xy_tickets(hist, mon, threshold=None, **base),
            lambda B, x: rule_xy_tickets(hist, mon, threshold=x, **base),
            0.005,
            0.99,
            False,
        ),
        Method(
            "peers_leloux",
            lambda B: _tk(pl(hist, mon, threshold=None, **base)),
            lambda B, k: _tk(pl(hist, mon, threshold=k, **base)),
            0.0,
            300.0,
            False,
        ),
        Method(
            "daily_z",
            lambda B: _tk(_b.daily_z(hist, mon, budget=B, **base)),
            lambda B, k: _tk(_b.daily_z(hist, mon, threshold=k, budget=B, **base)),
            0.0,
            300.0,
            False,
        ),
    ]

    def conf(B: float, thr: float | None) -> pd.DataFrame:
        W = _e12._window(B, N, 30)
        return _tk(cp(hist, mon, threshold=thr, budget=B, window=W, smooth=7, **base))

    methods.append(Method("conformal_peer", lambda B: conf(B, None), lambda B, t: conf(B, t), 0.5, 7.0, False))

    def rawz(B: float, spec: Any) -> pd.DataFrame:
        return _tk(_rr.ratectl(hist, mon, B, spec, groups, "Values"))

    basic = _rr.ControllerSpec()
    v1 = _rr.ControllerSpec(latch=True, k_rel=1.0, off_delay=7, warm=True)
    methods.append(Method("rawz_basic", lambda B: rawz(B, basic), lambda B, b: rawz(b, basic), 0.05, 400.0, True, True))
    methods.append(Method("v1_od7w", lambda B: rawz(B, v1), lambda B, b: rawz(b, v1), 0.05, 400.0, True, True))

    fast_cfg = Cfg("split", "evalue", (1.0, 0.0, 0.0), 8.0, 7)

    def fast(B: float) -> pd.DataFrame:
        return stats.tickets(fast_cfg, B, ("fast",)).drop(columns="channel")

    methods.append(Method("fast_only", fast, lambda B, b: fast(b), 0.05, 400.0, True, True))

    skspec = _sk.SkomedalSpec()
    cache: dict[str, Any] = {}

    def sk_unit() -> Any:
        if "u" not in cache:
            cache["u"] = _sk._prepare(hist, mon, skspec, groups, True)
        return cache["u"]

    def sk_alarm(B: float, scale: float) -> pd.DataFrame:
        u = sk_unit()
        key = f"cal{B}"
        if key not in cache:
            cache[key] = _sk._calibrate(u, skspec, B)
        cal = dict(cache[key])
        cal["h"] = cal["h"] * scale
        return _tk(_sk.skomedal_alarms(u, cal, skspec))

    methods.append(Method("skomedal", lambda B: sk_alarm(B, 1.0), sk_alarm, 0.02, 50.0, False, True))
    return methods


def match(method: Method, B: float, target: int, iters: int = 30) -> tuple[pd.DataFrame, float, int]:
    """Knob whose ticket count is closest to ``target`` (bisection; no labels). Returns (tickets, knob, count)."""
    assert method.knob is not None
    lo, hi = method.lo, method.hi
    tr = (lambda x: math.log(x)) if method.log else (lambda x: x)
    inv = (lambda y: math.exp(y)) if method.log else (lambda y: y)
    a, b = tr(lo), tr(hi)
    best: tuple[int, float, pd.DataFrame] | None = None

    def evaluate(y: float) -> int:
        nonlocal best
        x = inv(y)
        t = method.knob(B, x)  # type: ignore[misc] # ty: ignore[call-non-callable]
        n = len(t)
        if best is None or abs(n - target) < best[0] or (abs(n - target) == best[0] and n <= target):
            best = (abs(n - target), x, t)
        return n

    n_a, n_b = evaluate(a), evaluate(b)
    if (n_a - target) * (n_b - target) > 0:  # target not bracketed: the closest end stays best
        pass
    for _ in range(iters):
        if best is not None and best[0] == 0:
            break
        m = 0.5 * (a + b)
        n_m = evaluate(m)
        up = method.increasing
        # more knob -> more tickets if increasing
        if (n_m > target) == up:
            b = m
        else:
            a = m
    assert best is not None
    return best[2], best[1], len(best[2])


# ─── Bootstrap and J-statistics helpers ───────────────────────────────────────


def poisson_limit(M: float, m_months: int) -> float:
    """Poisson envelope of the worst of ``m_months`` months with expected count ``M``: M + z_(1 - 1/m) sqrt(M)."""
    z = float(norm.ppf(1 - 1 / m_months)) if m_months > 1 else 0.0
    return M + z * math.sqrt(M)


# ─── Tasks (run inside workers) ───────────────────────────────────────────────


def fold_from_dict(d: dict[str, Any]) -> Fold:
    return Fold(**d)


def design_task(fold: dict[str, Any], scenario: str, seed: int, budgets: list[float]) -> dict[str, Any]:
    """All grid configurations x budgets on one (fold, scenario, seed): ticket / EWR / by-month counts."""
    f = fold_from_dict(fold)
    case = build_case(f, scenario, seed)  # type: ignore[arg-type] # ty: ignore[invalid-argument-type]
    ex = case_exposure(case)
    eps = episode_table(case)
    st = Stats(case.X, case.ms, case.groups)
    rows = []
    for cfg in grid():
        for B in budgets:
            s = score(st.tickets(cfg, B), case, ex, per_episode=False)
            rows.append({"cfg": cfg.key, "B": B, **s})
    # equality with the library on the first configuration
    same = all(
        st.tickets(c, budgets[0]).equals(run_fleet_monitor(case, budgets[0], **monitor_kwargs(c)))
        for c in (grid()[0], grid()[-1], grid()[len(grid()) // 2 + 3])
    )
    return {"fleet": f.fleet, "fold": f.name, "scenario": scenario, "seed": seed, "months": ex["months"],
            "month_full": ex["month_full"], "um_by_month": ex["um_by_month"], "unit_months": ex["unit_months"],
            "lost": float(sum(eps["lost"])), "n_scored": len(eps["lost"]), "n_units": int(case.X.shape[1]),
            "n_masked": case.n_masked, "same_as_library": bool(same), "rows": rows}  # fmt: skip


def heldout_task(
    fold: dict[str, Any], scenario: str, seed: int, share: float, budgets: list[float], frozen: dict[str, Any]
) -> dict[str, Any]:
    """Frozen ``fleet_monitor`` (library call) and every baseline, default and load-matched, on one case."""
    f = Fold(**{**fold, "share": share})  # ty: ignore[invalid-argument-type]
    case = build_case(f, "stress" if scenario == "stress" else "std", seed)
    ex = case_exposure(case)
    eps = episode_table(case)
    st = Stats(case.X, case.ms, case.groups)
    methods = build_methods(case, st)
    rows: list[dict[str, Any]] = []

    def record(method: str, mode: str, B: float, tickets: pd.DataFrame, **extra: Any) -> None:
        rows.append({"method": method, "mode": mode, "B": B, **score(tickets, case, ex), **extra})

    for B in budgets:
        res = fm.fleet_monitor(case.X, case.ms, B, groups=case.groups, **frozen)  # ty: ignore[invalid-argument-type]
        ours = res.tickets
        diag = {k: [r.excess, r.bound, r.n_open, r.exposure, r.n_deep] for k, r in res.loops.items()}
        record("fleet_monitor", "default", B, ours, knob=None, diag=diag, target=None)
        target = int((pd.to_datetime(ours["open"]) >= case.ms).sum())
        for m in methods:
            record(m.name, "default", B, m.default(B), knob=None, diag=None, target=None)
            if m.knob is not None:
                tk, knob, _ = match(m, B, target)
                record(m.name, "matched", B, tk, knob=float(knob), diag=None, target=target)
    return {
        "scenario": scenario, "seed": seed, "months": ex["months"], "month_full": ex["month_full"],
        "um_by_month": ex["um_by_month"], "unit_months": ex["unit_months"], "n_units": int(case.X.shape[1]),
        "n_masked": case.n_masked, "seasonal": sorted(case.seasonal), "episodes": eps, "rows": rows,
    }  # fmt: skip
