"""Shared code of the SolarEdge case study (``case_*`` runs): one causal forward pass of every method on the fleet.

Not an experiment (no TOML). Protocol: ``research/results/case_study.md``. The fleet is ``data/se_daily.json``
(152 of the 156 modules, 8 strings, 214 data days 2021-06-17 .. 2022-02-16, unlabelled). History = the first
``history_days`` rows (jpv / jam protocol), monitored = the rest, strictly causal. Every configuration is the FROZEN one
of the pre-registrations (``jam_preregistration.md``, ``jpv_preregistration.md``); nothing is tuned on this data.

Methods (``run_methods``): ``Out`` = latched alarm matrix on the monitored rows + tickets (one per run of alarm days) +
status. epsilon-dependent methods are run per target epsilon (false alarms per unit-year, ``jam_core.budget_of``);
published-level methods once (``eps = None``). A method that cannot run on this history is returned with zero alarms and
``status = "n/a: ..."`` (never silently dropped).
"""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anomalydetection import competitors as _cp
from anomalydetection.baselines import _load_v2021, _pyod_layout
from anomalydetection.baselines import fleet as fleet_method
from anomalydetection.baselines import v2021 as v2021_method
from anomalydetection.controller import open_loop
from anomalydetection.core.model import MAD_TO_SIGMA, evaluate_model, fit_model, fleet_score, train_model
from anomalydetection.episodes import TICKET_COLUMNS, tickets_from_alarms
from anomalydetection.peer import PEER_METHODS, rule_xy_tickets


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c = _sibling("jam_core")
_jpv = c._jpv
ROOT = Path(__file__).resolve().parents[1]
EPS_FREE = (
    "v2021",
    "revised",
    "leloux_pub",
    "skomedal_pub",
    "rule_xy",
    "cambron_ewma",
    "papatheou_evs",
    "ali_peer_index",
    "cosmo_pub",
)
"""Methods with a published / default level that does not depend on the target epsilon (run once)."""
EXTENSIONS = ("v2021_wk", "revised_wk", "rolling_quantile_w90")
"""Additions of this study, not frozen configurations: weekly-refit replays of the two estimators; the rolling
quantile with the 90-row window (a design candidate of the jam pre-registration, never run held-out)."""
INSAMPLE = ("v2021_insample", "revised_insample")
"""Non-causal: fitted and scored on the same days (the 2021 reporting mode); descriptive only."""


@dataclass
class Out:
    method: str
    group: str
    eps: float | None
    alarms: pd.DataFrame
    tickets: pd.DataFrame
    status: str = "ok"
    info: dict[str, Any] = field(default_factory=dict)
    causal: bool = True
    extension: bool = False


# ─── Data ─────────────────────────────────────────────────────────────────────


def with_yields(values: pd.DataFrame, weight: float = 10.0) -> pd.DataFrame:
    """The (Values, Yields) frame of the 2021 pipeline from a modules frame: Yields = module energy over the mean of its
    string x ``weight`` (verified equal to ``json_to_df`` on the real data, ``tests/test_case_core.py``)."""
    string = np.array([u.rsplit(".", 1)[0] for u in values.columns])
    mean = values.T.groupby(string).transform("mean").T
    yields = values / mean * weight
    return pd.concat({"Values": values, "Yields": yields}, axis=1)


def real_fold(history_days: int = 60) -> tuple[Any, pd.DataFrame]:
    """(jam Fold with no labels, (Values, Yields) frame on the same naive index) of the real SolarEdge fleet."""
    X = _jpv._base("se")
    v = X["Values"]
    empty = pd.DataFrame({"unit": [], "cls": [], "depth": [], "onset": pd.to_datetime([]), "end": pd.to_datetime([])})
    lost = pd.DataFrame(0.0, index=v.index, columns=v.columns)
    fold = c.Fold("se", "case", X, v.index[history_days], empty, lost, "string", None, "case")
    return fold, with_yields(v)


# ─── 2021 estimator and its revision ──────────────────────────────────────────


def _estimator(fn, yframe: pd.DataFrame, H: int, classifier: str, c0: float, k: float | None, units: list[str]):
    kw = {} if k is None else {"k": k}
    a, _ = fn(yframe.iloc[:H], yframe.iloc[H:], classifier=classifier, c0=c0, random_state=42, **kw)
    return a.reindex(columns=units).fillna(False).astype(bool)


def estimator_alarms(
    which: str,
    yframe: pd.DataFrame,
    H: int,
    units: list[str],
    classifier: str,
    c0: float,
    k: float,
    refit: int | None = None,
) -> pd.DataFrame:
    """Alarm days (monitored rows) of the 2021 (``v2021``) or the revised (``fleet``) estimator, fitted on the history
    only (static) or refitted on all past rows every ``refit`` rows (replay)."""
    yframe = yframe.fillna(0.0)
    fn = v2021_method if which == "v2021" else fleet_method
    kk = None if which == "v2021" else k
    if refit is None:
        return _estimator(fn, yframe, H, classifier, c0, kk, units)
    parts = []
    for t0 in range(H, len(yframe), refit):
        tr, te = yframe.iloc[:t0], yframe.iloc[t0 : t0 + refit]
        kw = {} if kk is None else {"k": kk}
        a, _ = fn(tr, te, classifier=classifier, c0=c0, random_state=42, **kw)
        parts.append(a.reindex(columns=units).fillna(False).astype(bool))
    return pd.concat(parts)


def insample_alarms(which: str, yframe: pd.DataFrame, units: list[str], classifier: str, c0: float, k: float):
    yframe = yframe.fillna(0.0)
    fn = v2021_method if which == "v2021" else fleet_method
    kw = {} if which == "v2021" else {"k": k}
    a, _ = fn(yframe, yframe, classifier=classifier, c0=c0, random_state=42, **kw)
    return a.reindex(columns=units).fillna(False).astype(bool)


def story_scores(yframe: pd.DataFrame, H: int, story: str, classifier: str, c0: float, k: float) -> dict[str, Any]:
    """Decision-score series (all rows) and training threshold of the story module's own detector, for the 2021 and the
    revised estimator, fitted on the history rows only (``static``, causal beyond row H) and on all rows
    (``insample``, the 2021 reporting mode). Higher = more anomalous; alarm = score above the threshold."""
    yframe = yframe.fillna(0.0)
    out: dict[str, Any] = {}
    for which in ("v2021", "revised"):
        for mode, rows in (("static", H), ("insample", len(yframe))):
            tr = _pyod_layout(yframe.iloc[:rows])
            if which == "v2021":
                models = _load_v2021().train_model(tr, classifier, c0, 42)
                _, sc = _load_v2021().evaluate_model(models, _pyod_layout(yframe))
                sc = sc.loc[:, ~sc.columns.duplicated()]
            else:
                models = train_model(tr, classifier, c0, 42, k=k)
                _, sc = evaluate_model(models, _pyod_layout(yframe))
            out[f"{which}_{mode}"] = {
                "score": [float(v) for v in sc[story].to_numpy()],
                "threshold": float(models[story].threshold_),
                "fit_rows": rows,
            }
    return out


# ─── Methods ──────────────────────────────────────────────────────────────────


def _tickets_of(alarms: pd.DataFrame) -> pd.DataFrame:
    return tickets_from_alarms(alarms.astype(bool))[TICKET_COLUMNS]


def _ali_alarms(fold: Any, ctx: Any, H: int) -> pd.DataFrame:
    """Ali's peer index at the 1 % day budget: energy over the unit's 99.5 % history quantile (no clear-sky data)."""
    y = fold.X.xs("Values", level=0, axis=1).astype(float)
    cap = y.iloc[:H].quantile(0.995).where(lambda s: s > 0)
    sc, ok = _cp.ali_peer_scores(y / cap, H, None, True)
    return _cp.ali_peer_alarms(sc, ok, H, alpha=0.01)


def _cosmo_pub(fold: Any, ctx: Any) -> pd.DataFrame:
    """COSMO at its published alpha = 1e-5 on the 30-day mean (as ``bench_core`` ``cosmo_pub``)."""
    from scipy.stats import norm

    k = float(-norm.ppf(1e-5) / np.sqrt(30.0))
    return c._b.cosmo_z(ctx.hist, ctx.mon, threshold=k, standardise=True, groups=fold.groups)


def run_methods(fold: Any, yframe: pd.DataFrame, p: dict[str, Any], eps_list: list[float], insample: bool = False,
                extensions: bool = False) -> list[Out]:  # fmt: skip
    """Every method on one fold. ``p`` = frozen settings (amr_sb, amr_fast, ctl_key, rq_window, classifier, c0, k,
    refit)."""
    ctx = c.context(fold)
    H = len(ctx.hist)
    units = ctx.units
    outs: list[Out] = []
    cfg = c.cfg_from_key(p["ctl_key"])
    sk = c.Sk(fold, fold.groups)
    sk_ok = int(sk.u.monitored.sum())

    # epsilon-independent: published or default level
    for which, name in (("v2021", "v2021"), ("fleet", "revised")):
        a = estimator_alarms(
            "v2021" if which == "v2021" else "fleet", yframe, H, units, p["classifier"], p["c0"], p["k"]
        )
        outs.append(Out(name, "estimator", None, a, _tickets_of(a), info={"fit_rows": H}))
    a, tk = c.native(fold, "leloux_pub", 1.0)
    outs.append(Out("leloux_pub", "native", None, a[units], tk[TICKET_COLUMNS], info={"cut": 3.0}))
    if sk_ok:
        a, tk = c.native(fold, "skomedal_pub", 1.0, sk=sk)
        outs.append(Out("skomedal_pub", "native", None, a, tk))
    else:
        z = pd.DataFrame(False, index=ctx.mon.index, columns=units)
        outs.append(Out("skomedal_pub", "native", None, z, _tickets_of(z),
                        status=f"n/a: no unit has {sk.spec.min_in_control} in-control history days after Phase I "
                               f"(history {H} rows)", info={"monitored_units": 0}))  # fmt: skip
    rx = PEER_METHODS["rule_xy"](ctx.hist, ctx.mon, threshold=None, groups=fold.groups, feature="Values")
    rx = rx.reindex(columns=units).fillna(False).astype(bool)
    xy_tk = rule_xy_tickets(ctx.hist, ctx.mon, threshold=None, groups=fold.groups, feature="Values")
    xy_tk = xy_tk[xy_tk["unit"].isin(units)].reset_index(drop=True)[TICKET_COLUMNS]
    outs.append(Out("rule_xy", "native", None, rx, xy_tk, info={"x": 0.2}))
    # published competitors of research/baselines.md that run on <= 30 history days (opponent fix M2); the history
    # here is 60 rows. Same functions and settings as the benchmark rows (``bench_core``), groups = the whole fleet.
    for name, make, need in (
        ("cambron_ewma", lambda: _cp.cambron_ewma(ctx.hist, ctx.mon, k=3.0, groups="fleet"), 30),
        ("papatheou_evs", lambda: _cp.papatheou_evs(ctx.hist, ctx.mon, alpha=0.01, groups="fleet"), 30),
        ("ali_peer_index", lambda: _ali_alarms(fold, ctx, H), 20),
        ("cosmo_pub", lambda: _cosmo_pub(fold, ctx), 30),
    ):
        a = make().reindex(columns=units).fillna(False).astype(bool)
        outs.append(
            Out(name, "competitor", None, a, _tickets_of(a), info={"min_history_days": need, "history_rows": H})
        )
    if extensions:
        for which, name in (("v2021", "v2021_wk"), ("fleet", "revised_wk")):
            a = estimator_alarms(which, yframe, H, units, p["classifier"], p["c0"], p["k"], refit=p["refit"])
            outs.append(
                Out(name, "estimator", None, a, _tickets_of(a), extension=True, info={"refit_rows": p["refit"]})
            )
    if insample:
        for which, name in (("v2021", "v2021_insample"), ("fleet", "revised_insample")):
            a = insample_alarms(which, yframe, units, p["classifier"], p["c0"], p["k"])
            outs.append(Out(name, "estimator", None, a, _tickets_of(a), causal=False))

    specs = {"sb": c.amr_from_key(p["amr_sb"]), "fast": c.amr_from_key(p["amr_fast"])}
    n_valid_max = len(ctx.hist) + len(ctx.mon) - 1
    for eps in eps_list:
        B = c.budget_of(eps)
        for nm in ("leloux_gauss", "cosmo", "cosmo_std", "skomedal_eps", "farouq_730", "farouq_exp"):
            if nm == "skomedal_eps":
                if not sk_ok:
                    z = pd.DataFrame(False, index=ctx.mon.index, columns=units)
                    outs.append(
                        Out(nm, "native", eps, z, _tickets_of(z), status="n/a: no monitored unit (see skomedal_pub)")
                    )
                    continue
                a, tk = c.native(fold, nm, eps, sk=sk)
            else:
                a, tk = c.native(fold, nm, eps)
            info: dict[str, Any] = {}
            status = "ok"
            if nm.startswith("farouq"):
                pk = ("farouq_p", c.FAROUQ_WINDOW if nm == "farouq_730" else None)
                pv = np.asarray(fold._ctx[pk])
                min_p = float(np.nanmin(pv)) if np.isfinite(pv).any() else float("nan")
                info = {"min_p": min_p, "level": c.r_star(eps)}
                if not (min_p <= c.r_star(eps)):
                    status = (f"n/a: smallest attainable p {min_p:.4f} (= 1 / (valid past + 1)) exceeds the level "
                              f"{c.r_star(eps):.4f}; the method cannot alarm")  # fmt: skip
            outs.append(
                Out(nm, "native", eps, a[units] if nm != "skomedal_eps" else a, tk[TICKET_COLUMNS], status, info)
            )
        fs = c.scores(fold, "daily_z", eps)
        cut = float(c.gaussian_cut(B))  # not fs.default_cut: jam_core.scores caches the FleetScore across epsilon
        res = open_loop(fs.monitor, B, cut=cut, n=fs.n, off_delay=fs.off_delay)
        outs.append(Out("daily_z", "native", eps, res.alarms, res.tickets[TICKET_COLUMNS], info={"cut": cut}))
        for nm, win, ext in (("rolling_quantile", p["rq_window"], False), ("rolling_quantile_w90", 90, True)):
            if ext and not extensions:
                continue
            a, tk, info = c.rq_run(fold, win, eps, specs["fast"].n, specs["fast"].m)
            nv_max = float(c.rq_counts(fold, win)[1].max())
            need = c.rq_min_valid(win)  # corrected requirement (jam erratum): 24 for window 30, 30 for 90 / 365
            st = "ok" if nv_max >= need else (
                f"n/a: a window of {win} rows holds at most {nv_max:.0f} valid residuals (the low-energy gate masks "
                f"days), the rule needs {need}; it cannot alarm")  # fmt: skip
            outs.append(Out(nm, "native", eps, a, tk, st, {**info, "window": win, "max_valid": nv_max}, extension=ext))
        for fam, spec in specs.items():
            a, tk, info = c.amr_run(fold, spec, eps)
            outs.append(Out(f"amr_{fam}", "adaptive", eps, a, tk, info={**info, "spec": spec.key}))
        res = c.run_controller(fs, eps, cfg)
        ok, hist_rate = c.reachable(fs, eps, cfg)
        outs.append(Out("ticket_controller", "controller", eps, res.alarms, res.tickets[TICKET_COLUMNS],
                        info={"reachable": ok, "hist_rate": hist_rate, "cfg": cfg.key, "k_end": res.report.k_end,
                              "saturated_days": res.report.saturated_days}))  # fmt: skip
        for nm in ("aci", "conformal_pid", "shin_cfar", "bridges_threshold"):
            r = c.online(fold, nm, eps, "daily_z", cfg)
            outs.append(Out(nm, "controller", eps, r.alarms, r.tickets[TICKET_COLUMNS], info={"k_end": r.report.k_end}))
        n_c = int(np.ceil(1.0 / c.r_star(eps) - 1.0))
        z = pd.DataFrame(False, index=ctx.mon.index, columns=units)
        st = "ok" if n_c <= n_valid_max else (
            f"n/a: needs {n_c} valid past days per unit before its first p-value, "
            f"at most {n_valid_max} exist")  # fmt: skip
        if st == "ok":
            r = c.online(fold, "martinez_gil", eps, "daily_z", cfg)
            outs.append(Out("martinez_gil", "controller", eps, r.alarms, r.tickets[TICKET_COLUMNS]))
        else:
            outs.append(Out("martinez_gil", "controller", eps, z, _tickets_of(z), status=st, info={"n_c": n_c}))
    return outs


# ─── Fleet-wide days (descriptive label, not used by any method) ──────────────


def fleet_flags(df: pd.DataFrame, classifier: str, c0: float, seed: int, k: float) -> pd.Series:
    """E5's fleet chart: per-day median over modules of the pooled detector's decision scores (full period); a day is
    flagged when it exceeds median + k 1.4826 MAD of that series. Non-causal: only a descriptive label of days on which
    the whole fleet is unusual."""
    modules = list(df.columns.get_level_values(1).unique())
    stacked = df.stack(future_stack=True)
    clf = fit_model(stacked, classifier, c0, seed)
    scores = pd.Series(clf.decision_function(stacked), index=stacked.index).unstack()[modules]
    fs = fleet_score(scores)
    centre = float(fs.median())
    mad = float((fs - centre).abs().median())
    return fs > centre + k * MAD_TO_SIGMA * mad


# ─── Label-free summary of one method ─────────────────────────────────────────


def string_of(unit: str) -> str:
    return unit.rsplit(".", 1)[0]


def competition_rank(values: np.ndarray, i: int) -> tuple[int, int]:
    """(1 + number of strictly larger values, number of ties with i including itself)."""
    return int(1 + (values > values[i]).sum()), int((values == values[i]).sum())


def summarise(out: Out, window: pd.DatetimeIndex, units: list[str], flagged: pd.Series | None, hot: tuple[str, ...],
              story: str, cluster_min: int) -> dict[str, Any]:  # fmt: skip
    """Label-free numbers of one method on ``window`` (monitored rows): rate, operator load, fleet-wide share, string
    concentration, the story module's tickets."""
    al = out.alarms.reindex(index=window, columns=units).fillna(False).astype(bool)
    all_tk = out.tickets[out.tickets["unit"].isin(units)]
    tk = all_tk[(all_tk["open"] >= window[0]) & (all_tk["open"] <= window[-1])].reset_index(drop=True)
    carry = all_tk[(all_tk["open"] < window[0]) & (all_tk["close"] >= window[0])].reset_index(drop=True)
    # carry: tickets opened in the history and still open on the first monitored day. Not openings of the window (as in
    # jam scoring), but alarms the operator has, so they enter the alarm days, the story tickets and the alarmed sets.
    T, N = len(window), len(units)
    unit_years = T * N / c.DAYS_PER_YEAR
    n_open = len(tk)
    by_day = tk["open"].value_counts().reindex(window, fill_value=0).to_numpy(dtype=int)
    week = pd.Series(by_day).rolling(7, min_periods=1).sum().to_numpy()
    stock = al.sum(axis=1).to_numpy(dtype=int)
    u_open = tk["unit"].value_counts().reindex(units, fill_value=0).to_numpy(dtype=int)
    u_days = al.sum(axis=0).to_numpy(dtype=int)
    strings = np.array([string_of(u) for u in units])
    is_hot = np.isin(strings, hot)
    ev = np.array([string_of(u) in hot for u in tk["unit"]], dtype=bool) if n_open else np.zeros(0, dtype=bool)
    fl = (flagged.reindex(window).fillna(False).to_numpy(dtype=bool)
          if flagged is not None else np.zeros(T, dtype=bool))  # fmt: skip
    on_flag = fl[window.get_indexer(tk["open"])] if n_open else np.zeros(0, dtype=bool)
    if n_open:
        grp = tk.assign(string=tk["unit"].map(string_of)).groupby(["string", "open"]).size()
        clustered = int(grp[grp >= cluster_min].sum())
    else:
        clustered = 0
    top10 = int(np.sort(u_open)[::-1][:10].sum())
    m: dict[str, Any] = {
        "n_open": n_open, "unit_years": unit_years, "rate_per_unit_year": n_open / unit_years,
        "n_modules_alarmed": int((u_open > 0).sum()), "n_modules_alarm_days": int((u_days > 0).sum()),
        "alarm_day_share": float(al.to_numpy().mean()),
        "open_mean_per_day": n_open / T, "open_worst_day": int(by_day.max()), "open_worst_week": int(week.max()),
        "stock_mean": float(stock.mean()), "stock_max": int(stock.max()),
        "share_on_fleet_days": float(on_flag.mean()) if n_open else float("nan"),
        "fleet_day_share": float(fl.mean()),
        "share_hot_strings": float(ev.mean()) if n_open else float("nan"),
        "hot_module_share": float(is_hot.mean()),
        "rate_hot": float(u_open[is_hot].sum() / (T * is_hot.sum() / c.DAYS_PER_YEAR)),
        "rate_other": float(u_open[~is_hot].sum() / (T * (~is_hot).sum() / c.DAYS_PER_YEAR)),
        "cluster_share": clustered / n_open if n_open else float("nan"),
        "top10_share": top10 / n_open if n_open else float("nan"),
    }  # fmt: skip
    m["n_carry"] = len(carry)
    i = units.index(story)
    st = pd.concat([carry[carry["unit"] == story], tk[tk["unit"] == story]], ignore_index=True)
    rank_d, tie_d = competition_rank(u_days, i)
    rank_o, tie_o = competition_rank(u_open, i)
    first = st["open"].min() if len(st) else None
    m["story"] = {
        "n_tickets": len(st), "carried_in": bool(len(carry[carry["unit"] == story])), "alarm_days": int(u_days[i]),
        "first_open": None if first is None else str(pd.Timestamp(first).date()),
        "longest_ticket_days": int(((st["close"] - st["open"]).dt.days + 1).max()) if len(st) else 0,
        "rank_alarm_days": rank_d, "ties_alarm_days": tie_d, "rank_openings": rank_o, "ties_openings": tie_o,
        "intervals": [[str(pd.Timestamp(o).date()), str(pd.Timestamp(e).date())]
                      for o, e in zip(st["open"], st["close"], strict=True)],
    }  # fmt: skip
    m["arrays"] = {"unit_open": [int(v) for v in u_open], "unit_days": [int(v) for v in u_days],
                   "open_by_day": [int(v) for v in by_day]}  # fmt: skip
    return m
