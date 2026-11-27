"""Shared code of the real-label journal evaluation (J1 on Hill of Towie, J3, wind / non-PV parts of J7).

Not an experiment (no TOML). Pre-registration: ``experiments/jreal_preregistration.md`` (binding). Runs:
``jreal_design.py`` (walk-forward selection on Hill of Towie 2020-2024) and ``jreal_eval.py`` (one evaluation fleet
per run; thin wrappers ``jreal_<fleet>.py``). Summary: ``experiments/jreal_summarise.py``.

Protocol (SPEC9): one strictly causal forward pass per method on each fleet (history = the leading rows, monitored
days = the rest; decisions at t use rows <= t), all methods label-free; tickets from ``tickets_from_alarms`` (baselines)
or ``fleet_monitor(...).tickets`` (all channels, so "load" is the operator's total ticket count). Scoring by
``episodes.ticket_metrics`` (lag 2, grace 2) with one common exposure (valid unit-days / DAYS_PER_MONTH on the
monitored days), plus per-episode detection arrays for the paired bootstrap. Equal realised load: every baseline's
single knob (threshold, h multiplier, or the budget of the loop baselines) is bisected on the monitored days, without
labels, to the largest realised load <= the load of ``fleet_monitor`` on the same run.

Baselines (same base problem: label-free, operator ticket budget B, same residual): ``rule_xy``, ``peers_leloux``,
``daily_z`` (E15), ``conformal_peer``, ``raw_basic`` (``ratecontrol.rate_control`` on the daily robust z),
``v1_od7w`` (``rate_loop_variants``), ``skomedal`` (replay variant of ``skomedal_port``) and ``fm_fast``
(``fleet_monitor(channels=("fast",))``, the Direction 5 single layer).
"""

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy.stats import norm

from anomalydetection.datasets import (
    EXTERNAL_DIR,
    HOT_HELDOUT,
    RealLabels,
    care_status_labels,
    hill_of_towie_fault_labels,
    load_hill_of_towie,
    load_lead,
    pvdaq_2107_labels,
)
from anomalydetection.episodes import DAYS_PER_MONTH, TICKET_COLUMNS, ticket_metrics, tickets_from_alarms
from anomalydetection.fleetmon import fleet_monitor
from anomalydetection.peer import PEER_METHODS, _residuals, rule_xy_tickets


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_b = _sibling("daily_z_baselines")
_rc = _sibling("rate_loop_variants")
_core = _sibling("rate_loop")
_sk = _sibling("skomedal_port")

GRACE = 2
LAG = 2
GROUPS: Literal["string", "fleet"] = "string"
V1_OD7W = _rc.ControllerSpec(latch=True, k_rel=1.0, off_delay=7, warm=True)
BASIC = _core.Controller()
SK_SPEC = _sk.SkomedalSpec()
DUR_BINS = ("1", "2-6", "ge7")
HIST_DAYS_CARE = 120
"""CARE: history = the first 120 calendar days after the first day with >= 3 units reporting."""

FM_LIBRARY: dict[str, Any] = {}
"""fleet_monitor at its library defaults (all keyword arguments left at their defaults)."""

FM_FROZEN: dict[str, Any] = {
    "scheme": "split",
    "channels": ("fast", "yoy", "anchor"),
    "split": (0.5, 0.25, 0.25),
    "k_max": 5.0,
    "off_delay": 3,
}
"""Frozen config: the walk-forward rule of ``jreal_design`` on Hill of Towie 2020-2024 (selected on 2021-2022)."""

FM_DEEP: dict[str, Any] = {**FM_FROZEN, "deep_priority": True}
"""Secondary row (pre-registered, not selected by the rule): the frozen config with deep-priority openings."""


class Fleet(BaseModel):
    """One evaluation fleet: daily frame, labelled episodes, lost energy, history cut, exempt unit-days."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    name: str
    X: pd.DataFrame
    episodes: pd.DataFrame
    lost: pd.DataFrame
    history_end: pd.Timestamp
    exempt: pd.DataFrame | None = None
    """Unit-days of real but unlabelled stops (HoT commanded / grid / environment / unavailable), time x unit."""


def _first_day(X: pd.DataFrame, min_units: int = 3) -> pd.Timestamp:
    return X.index[(X["Values"].notna().sum(axis=1) >= min_units).to_numpy()][0]


def hot_exempt(years: list[int], root: Path, index: pd.DatetimeIndex, units: pd.Index) -> pd.DataFrame:
    """Unit-days inside non-fault, non-upgrade stop events of ``load_hill_of_towie`` (grace days either side)."""
    _, events = load_hill_of_towie(years=years, root=root)  # type: ignore[arg-type]
    events = events[events["cls"].isin(["commanded", "grid", "environment", "unavailable"])]
    out = pd.DataFrame(False, index=index, columns=units)
    for unit, onset, end in events[["unit", "onset", "end"]].itertuples(index=False):
        if unit in out.columns:
            out.loc[onset - pd.Timedelta(days=GRACE) : end + pd.Timedelta(days=GRACE), unit] = True
    return out


def build_fleet(name: str) -> Fleet:
    """Load a fleet by name (see the pre-registration for the rules); no label is used beyond the loaders'."""
    exempt = None
    if name == "hot_design":
        rl = hill_of_towie_fault_labels()
        hist_end = pd.Timestamp("2021-01-01")
    elif name == "hot_ho":
        root = EXTERNAL_DIR / HOT_HELDOUT
        rl = hill_of_towie_fault_labels(roots=[root])
        hist_end = pd.Timestamp("2017-01-01")
        exempt = hot_exempt([2016, 2017, 2018, 2019], root, rl.X.index, rl.X["Values"].columns)  # type: ignore
    elif name in ("2107", "2107_silver"):
        rl = pvdaq_2107_labels()
        keep = "outage" if name == "2107" else "silver_partial"
        rl = RealLabels(rl.X, rl.episodes[rl.episodes["cls"] == keep].reset_index(drop=True), rl.lost_energy)
        hist_end = pd.Timestamp("2018-11-01")
    elif name.startswith("care_"):
        farm, days = name[5].upper(), int(name[6])
        rl = care_status_labels(farm=farm, min_days=days)  # type: ignore
        X = rl.X.copy()
        X.loc[(X["Values"].notna().sum(axis=1) < 3).to_numpy()] = np.nan  # E12 / E17 rule: < 3 turbines -> NaN
        rl = RealLabels(X, rl.episodes, rl.lost_energy)
        hist_end = _first_day(X) + pd.Timedelta(days=HIST_DAYS_CARE)
    elif name == "lead":
        rl = load_lead(freq="D")
        hist_end = rl.X.index[0] + pd.Timedelta(days=120)
    else:
        raise ValueError(f"unknown fleet {name!r}")
    return Fleet(name=name, X=rl.X, episodes=rl.episodes, lost=rl.lost_energy, history_end=hist_end, exempt=exempt)


# ─── Exposure and tickets ─────────────────────────────────────────────────────


class Context(BaseModel):
    """Derived, method-independent quantities of a fleet run."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    hist: pd.DataFrame
    mon: pd.DataFrame
    units: list[str]
    monitored: list[str]
    """Units with >= WARM_MIN_DAYS valid history days (the others carry NaN statistics in every method)."""
    unit_months: float
    months: list[str]
    unit_months_by_month: list[float]
    scored: pd.DataFrame
    """Episodes with onset on the monitored days and a monitored unit (the recall denominator)."""
    lost: pd.DataFrame


def make_context(fleet: Fleet) -> Context:
    X = fleet.X
    hist, mon = X.loc[X.index < fleet.history_end], X.loc[X.index >= fleet.history_end]
    vals = X["Values"]
    units = [str(u) for u in vals.columns]
    nh = hist["Values"].notna().sum()
    monitored = [str(u) for u in nh.index[nh >= 30]]
    obs = mon["Values"][monitored].notna()
    unit_months = float(obs.to_numpy().sum() / DAYS_PER_MONTH)
    key = obs.index.to_period("M")
    by = obs.sum(axis=1).groupby(key).sum() / DAYS_PER_MONTH
    ep = fleet.episodes
    scored = ep[(ep["onset"] >= fleet.history_end) & ep["unit"].isin(monitored)].reset_index(drop=True)
    return Context(
        hist=hist, mon=mon, units=units, monitored=monitored, unit_months=unit_months,
        months=[str(m) for m in by.index], unit_months_by_month=[float(v) for v in by.to_numpy()],
        scored=scored, lost=fleet.lost.loc[fleet.lost.index >= fleet.history_end],
    )  # fmt: skip


def load_of(tickets: pd.DataFrame, ctx: Context) -> float:
    """Total tickets per 100 unit-months on the common exposure (a ticket opens on a monitored unit)."""
    t = tickets[tickets["unit"].isin(ctx.monitored)]
    return 100.0 * len(t) / ctx.unit_months


def alarms_tickets(alarms: pd.DataFrame) -> pd.DataFrame:
    return tickets_from_alarms(alarms.astype(bool))[TICKET_COLUMNS]


# ─── Methods ──────────────────────────────────────────────────────────────────


def fm_tickets(fleet: Fleet, ctx: Context, B: float, cfg: dict[str, Any]) -> pd.DataFrame:
    res = fleet_monitor(fleet.X, fleet.history_end, B, groups=GROUPS, **cfg)
    return res.tickets[TICKET_COLUMNS]


def _centred(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _residuals(ctx.hist, ctx.mon, "Values", GROUPS, True, True)


def peer_alarms(name: str, ctx: Context, thr: float | None, B: float) -> pd.DataFrame:
    """Alarms of a peer.py / E15 detector on the monitored days (``thr`` = None: label-free default)."""
    base = {"groups": GROUPS, "feature": "Values"}
    n_units = len(ctx.units)
    if name == "daily_z":
        return _b.daily_z(ctx.hist, ctx.mon, threshold=thr, budget=B, **base)
    if name == "conformal_peer":
        W = max(30, int(np.ceil(2 * 100 * DAYS_PER_MONTH / (B * n_units))))
        return PEER_METHODS["conformal_peer"](ctx.hist, ctx.mon, threshold=thr, budget=B, window=W, smooth=7, **base)
    return PEER_METHODS[name](ctx.hist, ctx.mon, threshold=thr, **base)


def peer_tickets(name: str, ctx: Context, thr: float | None, B: float) -> pd.DataFrame:
    """Tickets of ``peer_alarms``; the duration rule opens one per run of its minor and of its major rule."""
    if name == "rule_xy":
        return rule_xy_tickets(ctx.hist, ctx.mon, threshold=thr, groups=GROUPS, feature="Values")[TICKET_COLUMNS]
    return alarms_tickets(peer_alarms(name, ctx, thr, B))


def loop_alarms(name: str, ctx: Context, B: float) -> pd.DataFrame:
    """raw_basic / v1_od7w: closed loops on the daily robust z / the centred residual (as in the removed E17 runs)."""
    r_hist, r_mon = _centred(ctx)
    if name == "raw_basic":
        obs = ctx.mon["Values"].notna()
        z = _b._robust_daily_z(r_mon)
        a, _, _, _ = _core.control(z, obs, B, BASIC)
        return a.astype(bool)
    k1 = _rc.warm_k(r_hist.to_numpy(dtype=float), B, V1_OD7W)
    out, _ = _rc.control(r_mon.to_numpy(dtype=float), B, V1_OD7W, k1=k1)
    return pd.DataFrame(out, index=r_mon.index, columns=r_mon.columns)


class _Sk:
    """Skomedal Phase I once per fleet; alarms for a calibration (B) or an h multiplier."""

    def __init__(self, ctx: Context) -> None:
        self.u = _sk._prepare(ctx.hist, ctx.mon, SK_SPEC, GROUPS, True)
        self.cache: dict[float, dict[str, Any]] = {}

    def cal(self, B: float) -> dict[str, Any]:
        if B not in self.cache:
            self.cache[B] = _sk._calibrate(self.u, SK_SPEC, B)
        return self.cache[B]

    def alarms(self, B: float, mult: float = 1.0) -> pd.DataFrame:
        if not self.u.monitored.any():  # no unit with enough history: the method never alarms
            return pd.DataFrame(False, index=self.u.z_mon.index, columns=self.u.z_mon.columns)
        cal = dict(self.cal(B))
        cal["h"] = cal["h"] * mult
        return _sk.skomedal_alarms(self.u, cal, SK_SPEC)


def bisect_match(
    make: Callable[[float], pd.DataFrame], target: float, ctx: Context, lo: float, hi: float, decreasing: bool,
    iters: int = 28,
) -> tuple[float, pd.DataFrame, float]:  # fmt: skip
    """Knob x with the largest realised load <= ``target`` (label-free equal-load matching).

    ``decreasing``: load falls as x grows (thresholds, h multiplier); the bracket [lo, hi] is widened upward by
    doubling until its upper end is within target. Otherwise load grows with x (a loop's budget): the largest x
    in [lo, hi] within target. If the target is unreachable the extreme closest to it is returned."""

    def f(x: float) -> tuple[pd.DataFrame, float]:
        t = make(x)
        return t, load_of(t, ctx)

    if decreasing:
        good, bad = hi, lo  # good = within target, bad = above target
        for _ in range(30):
            t, ld = f(good)
            if ld <= target:
                break
            good = lo + 2 * (good - lo) if good > lo else 1.0
        t_lo, l_lo = f(lo)
        if l_lo <= target:
            return lo, t_lo, l_lo
    else:
        t_hi, l_hi = f(hi)
        if l_hi <= target:
            return hi, t_hi, l_hi
        t, ld = f(lo)
        if ld > target:
            return lo, t, ld
        good, bad = lo, hi
    best = (good, *f(good))
    for _ in range(iters):
        mid = (good + bad) / 2
        t, ld = f(mid)
        if ld <= target:
            good, best = mid, (mid, t, ld)
        else:
            bad = mid
    return best


# ─── Scoring ──────────────────────────────────────────────────────────────────


def _dur_bin(days: np.ndarray) -> np.ndarray:
    return np.where(days <= 1, "1", np.where(days <= 6, "2-6", "ge7"))


def episode_detection(tickets: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    """Days from onset to the first ticket of the unit opening in [onset, end + grace]; -1 = missed."""
    out = np.full(len(scored), -1, dtype=int)
    for k, (unit, onset, end) in enumerate(scored[["unit", "onset", "end"]].itertuples(index=False)):
        opens = tickets.loc[tickets["unit"] == unit, "open"]
        hit = opens[(opens >= onset) & (opens <= end + pd.Timedelta(days=GRACE))]
        if len(hit):
            out[k] = int((hit.min() - onset).days)
    return out


def false_flags(tickets: pd.DataFrame, fleet: Fleet, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    """Per ticket on a monitored unit: (false, false and not exempt). False = opens outside every episode window."""
    t = tickets[tickets["unit"].isin(ctx.monitored)].reset_index(drop=True)
    g = pd.Timedelta(days=GRACE)
    false = np.ones(len(t), dtype=bool)
    exempt_hit = np.zeros(len(t), dtype=bool)
    for u, idx in t.groupby("unit").groups.items():
        mine = fleet.episodes[fleet.episodes["unit"] == u]
        opens = t.loc[idx, "open"].to_numpy()
        if len(mine):
            on, en = mine["onset"].to_numpy(), (mine["end"] + g).to_numpy()
            false[idx] = ~((opens[:, None] >= on) & (opens[:, None] <= en)).any(axis=1)
        if fleet.exempt is not None and u in fleet.exempt.columns:
            col = fleet.exempt[u]
            for i in idx:
                exempt_hit[i] = bool(col.loc[t.at[i, "open"] : t.at[i, "close"]].any())
    return false, false & ~exempt_hit


def worst_month(tickets: pd.DataFrame, ctx: Context, B: float) -> dict[str, float]:
    """Worst full calendar month / B and the Poisson envelope M + z_(1-1/m) sqrt(M) / B at the realised rate."""
    t = tickets[tickets["unit"].isin(ctx.monitored)]
    month = pd.PeriodIndex(t["open"], freq="M").astype(str)
    cnt = pd.Series(1, index=month).groupby(level=0).sum()
    um = pd.Series(ctx.unit_months_by_month, index=ctx.months)
    full = um.index[1:-1] if len(um) > 2 else um.index
    if len(full) == 0:
        return {"worst_month": float("nan"), "envelope": float("nan"), "n_months": 0}
    c = cnt.reindex(full).fillna(0.0)
    u = um.loc[full]
    rate = load_of(tickets, ctx)
    M = rate * u.mean() / 100.0
    m = len(full)
    z = float(norm.ppf(1 - 1 / m)) if m > 1 else 0.0
    return {
        "worst_month": float((c / (B * u / 100.0)).max()),
        "envelope": float((M + z * np.sqrt(M)) / (B * u.mean() / 100.0)) if M > 0 else float("nan"),
        "n_months": m,
    }


def yearly_load(tickets: pd.DataFrame, ctx: Context) -> dict[str, float]:
    """Tickets per 100 unit-months by calendar year (partial years included, own exposure)."""
    t = tickets[tickets["unit"].isin(ctx.monitored)]
    yr = pd.DatetimeIndex(t["open"]).year  # type: ignore
    cnt = pd.Series(1, index=yr).groupby(level=0).sum()
    um = (
        pd.Series(
            ctx.unit_months_by_month,
            index=pd.PeriodIndex(ctx.months, freq="M").year,  # type: ignore
        )
        .groupby(level=0)
        .sum()
    )
    return {str(y): float(100 * cnt.get(y, 0) / um.loc[y]) for y in um.index}


def score(
    tickets: pd.DataFrame, fleet: Fleet, ctx: Context, B: float | None, with_months: bool = True
) -> dict[str, Any]:  # fmt: skip
    """All metrics of one ticket table (a plain dict of floats / lists, JSON friendly)."""
    ep_all = fleet.episodes
    tickets = tickets[tickets["unit"].isin(ctx.monitored)].reset_index(drop=True)
    m = ticket_metrics(
        tickets, ep_all, ctx.lost, n_unit_months=ctx.unit_months, lag=LAG, grace=GRACE,
        monitor_start=fleet.history_end, budget=B,
    )  # fmt: skip
    det = episode_detection(tickets, ctx.scored)
    dur = (ctx.scored["end"] - ctx.scored["onset"]).dt.days.to_numpy() + 1
    bins = _dur_bin(dur)
    false, false_ex = false_flags(tickets, fleet, ctx)
    scale = 100.0 / ctx.unit_months
    out: dict[str, Any] = {
        "load": load_of(tickets, ctx),
        "n_tickets": int(tickets["unit"].isin(ctx.monitored).sum()),
        "n_false": int(false.sum()),
        "n_false_exempt": int(false_ex.sum()),
        "false_per_100": float(false.sum() * scale),
        "false_per_100_exempt": float(false_ex.sum() * scale),
        "false_ticket_days_per_100": float(m["false_ticket_days_per_100_unit_months"]),
        "recall": float((det >= 0).mean()) if len(det) else float("nan"),
        "recall_covered": float(m["recall_covered"]),
        "ewr": float(m["ewr"]),
        "ewr_covered": float(m["ewr_covered"]),
        "ttd_median": float(np.median(det[det >= 0])) if (det >= 0).any() else float("nan"),
        "ttd_p90": float(np.percentile(det[det >= 0], 90)) if (det >= 0).any() else float("nan"),
        "precision": float(m["precision"]),
        "n_episodes": int(len(det)),
        "n_detected": int((det >= 0).sum()),
        "ttd": [int(d) for d in det],
        "recall_by_dur": {b: float((det[bins == b] >= 0).mean()) if (bins == b).any() else float("nan")
                          for b in DUR_BINS},
        "n_by_dur": {b: int((bins == b).sum()) for b in DUR_BINS},
        "yearly_load": yearly_load(tickets, ctx),
    }  # fmt: skip
    if B is not None:
        out |= {"load_ratio": out["load"] / B} | worst_month(tickets, ctx, B)
    if with_months:
        t = tickets[tickets["unit"].isin(ctx.monitored)]
        month = pd.PeriodIndex(t["open"], freq="M").astype(str)
        cnt = pd.Series(1, index=month).groupby(level=0).sum()
        out["tickets_by_month"] = [int(cnt.get(mm, 0)) for mm in ctx.months]
    if int(m["n_detected"]) != out["n_detected"]:
        raise RuntimeError(f"detection mismatch with ticket_metrics: {m['n_detected']} vs {out['n_detected']}")
    return out


# ─── Statistics ───────────────────────────────────────────────────────────────


def paired_bootstrap(
    det_a: np.ndarray, det_b: np.ndarray, units: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:  # fmt: skip
    """Recall(a) - recall(b) with the 95 % percentile CI; resamples whole units (blocks) with replacement."""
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
