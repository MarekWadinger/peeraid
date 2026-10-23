# type: ignore
"""Diagnosis: what the 10-min SCADA and status logs show on the day of every false outage opening (exempt convention).

The outage type of ``alarm_types`` (d_big = 0.5, 90-day protected baseline) is rerun on the v6 folds exactly as in
``types_wind``; its false openings (``simple_core.ticket_flags``, ``false_ex``) are then classified, one class each,
by the largest positive part of the day's deficit. Nothing in the method is changed or tuned; every cut below is OURS
and only labels the diagnosis (``research/results/hot_false_outages.md``).

Decomposition of x = d - b on the opening day (all parts are fractions of the day's peer-median energy E_med):
the unit's energy shortfall E_med - E_u is split over the 10-min periods of the day into missing data, stops shorter
than one day (fault / other), derating or curtailment, and the rest (running, unlimited; includes the difference
between the median of daily sums and the sum of per-period medians); the protected baseline b adds its own part.

- Hill of Towie (``wtc_*`` fields): ``wtc_ActPower_mean`` (power; NaN = missing), ``wtc_ScReToOp_timeon`` (< 300 s =
  down, runs merged as ``load_hill_of_towie``), ``wtc_ScTurSto / ScGrdSto / ScEnvSto / ScComSto_timeon`` (run cause),
  ``wtc_PowerRef_endvalue`` (limit), ``wtc_AcWindSp_mean`` (wind), the alarm log (icing codes 102, 8210, 8230, 8234-6).
- Penmanshiel, Kelmarsh: ``Energy Export (kWh)``, ``Wind speed (m/s)`` and the status log (Stop rows by IEC category,
  Curtailment and Warning "Partial Performance" rows, messages containing "cing"). No setpoint field exists.
"""

import time
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection import datasets as D
from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import _prepare, _simulate


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")

CLASSES = [
    "a_fault_stop_under_1d",
    "b_other_stop_not_exempt",
    "c_derating_or_curtailment",
    "d_partial_data",
    "e_low_wind",
    "f_icing",
    "f_local_wind_deficit",
    "g_unexplained",
    "h_baseline_offset",
    "i_long_stop_unlabelled",
]
ICE_CODES = {102, 8210, 8230, 8234, 8235, 8236}
RATED_KW = {"hot": 2300.0, "penmanshiel": 2050.0, "kelmarsh": 2050.0}
PARTS = ["missing", "fault_short", "other_short", "long_stop", "limited", "residual", "baseline"]
FLICKER_DAYS = 7
BASELINE_HIGH = 0.25


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    low_wind_shares: list[float] = [0.05, 0.10, 0.15]
    """Low wind = peer-median daily energy below this share of one turbine's rated day (ours; the class table uses the
    middle one)."""
    wind_ratio_cut: float = 0.85
    """Local wind deficit = the unit's own mean wind below this share of the fleet-median wind that day (ours)."""


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Opening(_S):
    unit: str
    day: str
    cls: str
    d: float
    x: float
    b: float
    e_med_kwh: float


class Fleet(_S):
    fleet: str
    unit_years: float
    n_units: int
    n_openings: int
    n_false_raw: int
    n_false_exempt: int
    n_labelled_episodes: int
    classes: dict[str, int]
    classes_per_unit_year: dict[str, float]
    low_wind_sensitivity: dict[str, dict[str, int]]
    dominant_part: dict[str, int]
    margins: dict[str, float]
    by_unit: dict[str, dict[str, int]]
    dispersion: dict[str, float]
    baseline_units: dict[str, dict[str, float]]
    stop_hours_median: dict[str, float]
    openings: list[Opening]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


# ─── per-opening parts ────────────────────────────────────────────────────────────────────────────────────────


def _xb(b: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Peer residual r, x = r - b and the protected baseline b on the fold (the simple rule's own recursion)."""
    r, n_hist = _prepare(b.ctx.hist, b.ctx.mon, 0.5, 0.05, "string", "Values")
    _, _, x, base = _simulate(r.to_numpy(dtype=float), n_hist, 90, 0.5, 0.05, 7)
    return r, pd.DataFrame(x, index=r.index, columns=r.columns), pd.DataFrame(base, index=r.index, columns=r.columns)


def _false_openings(c: Any, sc: Any, b: Any) -> tuple[pd.DataFrame, int]:
    units = b.ctx.units
    ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, groups="string")
    ep = ep[ep["unit"].isin(units) & (ep["type"] == "outage")]
    _, tk = c._alarm_out(c._units(b, tc.alarm_frame(ep, b.ctx.mon.index, units)))
    fl = sc.ticket_flags(c, b, tk)
    mon = tk[tk["unit"].isin(units)]
    mon = mon[(mon["open"] >= b.fold.hist_end) & (mon["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
    mon = pd.concat([mon, fl[["false", "false_ex"]]], axis=1)
    mon["day"] = pd.to_datetime(mon["open"]).dt.normalize()
    return mon, len(mon)


def _hot_parts(mon: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    roots = [D.EXTERNAL_DIR, D.EXTERNAL_DIR / D.HOT_HELDOUT]
    s = D._hot_scada_roots(roots, None)
    alarms = pd.concat([D.load_hill_of_towie_alarms(root=r) for r in roots])
    ice = alarms[alarms["code"].isin(ICE_CODES)]
    power, ready, ref = s["wtc_ActPower_mean"], s["wtc_ScReToOp_timeon"], s["wtc_PowerRef_endvalue"]
    wind = s["wtc_AcWindSp_mean"]
    units, n = list(power.columns), len(power)
    limit = ref.where(~(ref.shift(1) < ref), ref.shift(1))
    down = (ready < 300).to_numpy()
    timers = {
        "fault": s["wtc_ScTurSto_timeon"],
        "grid": s["wtc_ScGrdSto_timeon"],
        "environment": s["wtc_ScEnvSto_timeon"],
        "commanded": s["wtc_ScComSto_timeon"],
    }
    run_len = np.zeros((n, len(units)), dtype=int)
    run_cls = np.full((n, len(units)), "", dtype=object)
    for j in range(len(units)):  # the runs of D._hot_downtime (merged across <= 6 ready periods)
        ii = np.flatnonzero(down[:, j])
        if not len(ii):
            continue
        gaps = np.flatnonzero(np.diff(ii) > 7)
        for a, z in zip(ii[np.r_[0, gaps + 1]], ii[np.r_[gaps, len(ii) - 1]], strict=True):
            tot = {k: np.nansum(t.iloc[a : z + 1, j].to_numpy()) for k, t in timers.items()}
            run_len[a : z + 1, j] = z - a + 1
            run_cls[a : z + 1, j] = max(tot, key=tot.get) if max(tot.values()) > 0 else "unavailable"
    day = power.index.normalize()
    span = pd.Series(np.arange(n), index=power.index).groupby(day).agg(["min", "max"])
    P, M, W, lim = power.to_numpy(), power.median(axis=1).to_numpy(), wind.to_numpy(), limit.to_numpy()
    ice_by = {u: g for u, g in ice.groupby("unit")}
    rows = []
    for t in mon.itertuples():
        j, d = units.index(t.unit), t.day
        a, z = span.loc[d, "min"], span.loc[d, "max"] + 1
        p, m = P[a:z, j], M[a:z]
        miss = np.isnan(p)
        gap = np.where(np.isnan(m), 0.0, m - np.nan_to_num(p, nan=0.0)) / 6
        dn = down[a:z, j] & ~miss
        rl, rc = run_len[a:z, j], run_cls[a:z, j]
        limited = ~miss & ~dn & (lim[a:z, j] < RATED_KW["hot"])
        short = dn & (rl * 10 <= 24 * 60)
        fault, other = short & (rc == "fault"), short & (rc != "fault")
        e_med, e_u = X.loc[d].median(), X.loc[d, t.unit]
        ig = ice_by.get(t.unit)
        hit = ig is not None and bool(((ig["on"] < d + pd.Timedelta(days=1)) & (ig["off"].fillna(ig["on"]) >= d)).any())
        cause = Counter(rc[other])
        parts = {
            "missing": gap[miss].sum(),
            "fault_short": gap[fault].sum(),
            "other_short": gap[other].sum(),
            "long_stop": gap[dn & ~short].sum(),
            "limited": gap[limited].sum(),
        }
        parts["residual"] = (e_med - e_u) - sum(parts.values())
        rows.append(
            {
                "e_med": e_med,
                **{k: v / e_med for k, v in parts.items()},
                "ice": hit,
                "own_wind": float(np.nanmean(W[a:z, j])) if (~np.isnan(W[a:z, j])).any() else np.nan,
                "fleet_wind": float(np.nanmedian(W[a:z])) if (~np.isnan(W[a:z])).any() else np.nan,
                "h_fault": float(fault.sum() / 6),
                "h_other": float(other.sum() / 6),
                "other_cause": cause.most_common(1)[0][0] if cause else "",
            }
        )
    return pd.DataFrame(rows, index=mon.index)


def _cubico_parts(mon: pd.DataFrame, X: pd.DataFrame, farm: str) -> pd.DataFrame:
    prefix = D.CUBICO_FARMS[farm]
    sc = D._cubico_parts(D.EXTERNAL_DIR, farm, "scada", None)
    sc = sc[sc.drop(columns=["time", "turbine"]).notna().any(axis=1)]
    sc = sc.assign(time=pd.to_datetime(sc["time"]), unit=prefix + "." + sc["turbine"])
    sc = sc.drop_duplicates(["time", "unit"], keep="last")
    energy = sc.pivot(index="time", columns="unit", values="Energy Export (kWh)").astype(float)
    grid = pd.date_range(energy.index[0], energy.index[-1], freq="10min")
    energy = energy.reindex(grid)
    wind = sc.pivot(index="time", columns="unit", values="Wind speed (m/s)").astype(float).reindex(grid)
    med = energy.median(axis=1)
    st = D._cubico_parts(D.EXTERNAL_DIR, farm, "status", None).copy()
    st["unit"] = prefix + "." + st["turbine"]
    st["s"] = pd.to_datetime(st["Timestamp start"])
    st["e"] = pd.to_datetime(
        st["Timestamp end"].where(st["Timestamp end"].str.match(r"^\d{4}-", na=False)), errors="coerce"
    )
    st = st[st["s"].notna()]
    for col in ("s", "e"):
        if st[col].dt.tz is not None:
            st[col] = st[col].dt.tz_localize(None)
    stops = st[(st["Status"] == "Stop") & st["e"].notna() & (st["e"] > st["s"])].sort_values(["unit", "s"])
    runs: dict[str, list[list[pd.Timestamp]]] = {}  # merged across <= 1 h, every IEC category (as ``cubico_exempt``)
    for u, g in stops.groupby("unit"):
        rr: list[list[pd.Timestamp]] = []
        for s0, e0 in zip(g["s"], g["e"], strict=True):
            if rr and s0 - rr[-1][1] <= pd.Timedelta(hours=1):
                rr[-1][1] = max(rr[-1][1], e0)
            else:
                rr.append([s0, e0])
        runs[u] = rr
    partial = st[
        (st["Status"] == "Curtailment") | ((st["Status"] == "Warning") & (st["IEC category"] == "Partial Performance"))
    ]
    partial = partial[partial["e"].notna() & (partial["e"] > partial["s"])]
    ice = st[st["Message"].fillna("").str.contains("cing")]
    day1 = pd.Timedelta(days=1)

    def cover(rows: pd.DataFrame, ps: np.ndarray, pe: np.ndarray) -> np.ndarray:
        out = np.zeros(144)
        for s0, e0 in zip(rows["s"].to_numpy(), rows["e"].to_numpy(), strict=True):
            out = np.maximum(
                out,
                np.clip(np.minimum(pe, e0) - np.maximum(ps, s0), np.timedelta64(0, "s"), None)
                / np.timedelta64(600, "s"),
            )
        return out

    out = []
    for t in mon.itertuples():
        d, u = t.day, t.unit
        idx = pd.date_range(d, periods=144, freq="10min")
        ps = idx.to_numpy()
        pe = ps + np.timedelta64(10, "m")
        e, m = energy[u].reindex(idx).to_numpy(), med.reindex(idx).to_numpy()
        miss = np.isnan(e)
        gap = np.where(np.isnan(m), 0.0, m - np.nan_to_num(e, nan=0.0))
        g = stops[(stops["unit"] == u) & (stops["e"] > d) & (stops["s"] < d + day1)]
        long_runs = [(a, z) for a, z in runs.get(u, []) if z > d and a < d + day1 and z - a >= pd.Timedelta(hours=24)]
        is_long = np.array(
            [any(a <= s0 and e0 <= z for a, z in long_runs) for s0, e0 in zip(g["s"], g["e"], strict=True)], dtype=bool
        )
        gl, gf = g[is_long], g[~is_long]
        w_long = np.where(miss, 0, cover(gl, ps, pe))
        w_fault = np.where(miss, 0, np.minimum(cover(gf[gf["IEC category"] == "Forced outage"], ps, pe), 1 - w_long))
        w_other = np.where(
            miss, 0, np.minimum(cover(gf[gf["IEC category"] != "Forced outage"], ps, pe), 1 - w_long - w_fault)
        )
        w_part = np.where(
            miss,
            0,
            np.minimum(
                cover(partial[(partial["unit"] == u) & (partial["e"] > d) & (partial["s"] < d + day1)], ps, pe),
                1 - w_long - w_fault - w_other,
            ),
        )
        e_med, e_u = X.loc[d].median(), X.loc[d, u]
        parts = {
            "missing": gap[miss].sum(),
            "fault_short": (gap * w_fault).sum(),
            "other_short": (gap * w_other).sum(),
            "long_stop": (gap * w_long).sum(),
            "limited": (gap * w_part).sum(),
        }
        parts["residual"] = (e_med - e_u) - sum(parts.values())
        ig = ice[(ice["unit"] == u) & (ice["e"].fillna(ice["s"]) >= d) & (ice["s"] < d + day1)]
        wd = wind.reindex(idx)
        cats = gf[gf["IEC category"] != "Forced outage"]["IEC category"].value_counts()
        out.append(
            {
                "e_med": e_med,
                **{k: v / e_med for k, v in parts.items()},
                "ice": bool(len(ig)),
                "own_wind": float(wd[u].mean()) if wd[u].notna().any() else np.nan,
                "fleet_wind": float(np.nanmedian(wd.to_numpy())) if wd.notna().any().any() else np.nan,
                "h_fault": float(w_fault.sum() / 6),
                "h_other": float(w_other.sum() / 6),
                "other_cause": cats.idxmax() if len(cats) else "",
            }
        )
    return pd.DataFrame(out, index=mon.index)


# ─── classes and fleet summary ────────────────────────────────────────────────────────────────────────────────


def _classify(df: pd.DataFrame, rated_day: float, low_share: float, wind_ratio: float) -> pd.Series:
    """One class per opening: the largest positive part of x; the unlimited-running part is split by evidence."""
    dom = df[PARTS].idxmax(axis=1)
    low = df["e_med"] < low_share * rated_day
    local = (df["own_wind"] / df["fleet_wind"]) < wind_ratio
    res = np.select([df["ice"], low, local], ["f_icing", "e_low_wind", "f_local_wind_deficit"], "g_unexplained")
    return pd.Series(
        np.select(
            [
                dom == "missing",
                dom == "fault_short",
                dom == "other_short",
                dom == "limited",
                dom == "long_stop",
                dom == "baseline",
            ],
            [
                "d_partial_data",
                "a_fault_stop_under_1d",
                "b_other_stop_not_exempt",
                "c_derating_or_curtailment",
                "i_long_stop_unlabelled",
                "h_baseline_offset",
            ],
            res,
        ),
        index=df.index,
    )


def _dispersion(
    r: pd.DataFrame, x: pd.DataFrame, hist_end: pd.Timestamp, rated_day: float, units: list[str]
) -> dict[str, float]:
    """Fleet-level ratio statistics on the monitored valid days (label free)."""
    cols = [u for u in units if u in r.columns]
    rm, xm = r.loc[r.index >= hist_end, cols], x.loc[x.index >= hist_end, cols]
    unit_med = rm.median()
    out = {
        "unit_median_r_min": float(unit_med.min()),
        "unit_median_r_max": float(unit_med.max()),
        "unit_median_r_iqr": float(unit_med.quantile(0.75) - unit_med.quantile(0.25)),
        "share_valid_unit_days_x_below_minus_half": float((xm < -0.5).sum().sum() / xm.notna().sum().sum()),
    }
    return out


def _fleet(name: str, c: Any, sc: Any, cfg: Config) -> Fleet:
    b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
    X, units, hist_end = b.fold.X["Values"], list(b.ctx.units), b.fold.hist_end
    mon, n_open = _false_openings(c, sc, b)
    fx = mon[mon["false_ex"]].copy()
    parts = _hot_parts(fx, X) if name == "hot" else _cubico_parts(fx, X, name)
    r, xd, bd = _xb(b)
    fx["d"] = [r.loc[d, u] for d, u in zip(fx["day"], fx["unit"], strict=True)]
    fx["x"] = [xd.loc[d, u] for d, u in zip(fx["day"], fx["unit"], strict=True)]
    fx["b"] = [bd.loc[d, u] for d, u in zip(fx["day"], fx["unit"], strict=True)]
    df = pd.concat([fx, parts], axis=1)
    df["baseline"] = df["b"]
    rated_day = RATED_KW[name] * 24
    mid = cfg.low_wind_shares[len(cfg.low_wind_shares) // 2]
    df["cls"] = _classify(df, rated_day, mid, cfg.wind_ratio_cut)
    uy = float(b.ctx.unit_years)
    counts = {k: int((df["cls"] == k).sum()) for k in CLASSES}
    sens = {
        str(s): {k: int((_classify(df, rated_day, s, cfg.wind_ratio_cut) == k).sum()) for k in CLASSES}
        for s in cfg.low_wind_shares
    }
    # day-level context of the residual evidence
    em_mon = X.median(axis=1)
    em_mon = em_mon[em_mon.index >= hist_end]
    valid_days_low = float((em_mon < mid * rated_day).mean())
    prev = mon.sort_values(["unit", "open"]).assign(
        gap=lambda z: (z["open"] - z.groupby("unit")["close"].shift(1)).dt.days
    )
    gap = prev.loc[fx.index, "gap"]
    per_day = mon.groupby("day").size()
    n_units = len(units)
    disp = _dispersion(r, xd, hist_end, rated_day, units)
    disp["share_monitored_days_low_wind"] = valid_days_low
    for lo, hi, tag in ((0.0, mid, "low"), (mid, 9.0, "high")):
        sel = (em_mon >= lo * rated_day) & (em_mon < hi * rated_day)
        rr = r.loc[r.index >= hist_end][units].loc[
            sel.reindex(r.loc[r.index >= hist_end].index, fill_value=False).to_numpy()
        ]
        v = rr.to_numpy().ravel()
        v = v[~np.isnan(v)]
        disp[f"mad_sd_r_{tag}_wind_days"] = (
            float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else float("nan")
        )
    by_unit = {u: dict(Counter(df.loc[df["unit"] == u, "cls"])) for u in sorted(df["unit"].unique())}
    base_units = {}
    for u, g in df[df["cls"] == "h_baseline_offset"].groupby("unit"):
        if len(g) < 10:
            continue
        ru = r[u][r.index >= hist_end]
        hi = em_mon.reindex(ru.index) >= mid * rated_day
        rv = r[u].dropna()
        free = rv.rolling(90, min_periods=90).median().shift(1)  # causal 90-valid-day median of ALL days (unprotected)
        free_at = free.reindex(g["day"]).to_numpy()
        base_units[u] = {
            "n": float(len(g)),
            "median_unprotected_90d_median_at_opening": float(np.nanmedian(free_at)),
            "share_still_below_half_with_unprotected_baseline": float(np.mean((g["d"].to_numpy() - free_at) < -0.5)),
            "median_b": float(g["b"].median()),
            "median_d_at_opening": float(g["d"].median()),
            "median_r_low_wind_days": float(ru[~hi].median()),
            "median_r_other_days": float(ru[hi].median()),
        }
    margins = {
        "share_opening_with_peer_ratio_at_least_half": float((df["d"] >= -0.5).mean()),
        "share_baseline_at_least_0.25": float((df["b"] >= BASELINE_HIGH).mean()),
        "share_within_7_days_of_previous_close": float((gap <= FLICKER_DAYS).mean()),
        "share_on_day_with_30pct_of_units_opening": float((df["day"].map(per_day) >= 0.3 * n_units).mean()),
        "n_true_openings": float(n_open - int(mon["false"].sum())),
        "median_e_med_share_of_rated_day": float((df["e_med"] / rated_day).median()),
    }
    stop_h = {
        "fault_short_median_hours": float(df.loc[df["h_fault"] > 0, "h_fault"].median())
        if (df["h_fault"] > 0).any()
        else float("nan"),
        "other_short_median_hours": float(df.loc[df["h_other"] > 0, "h_other"].median())
        if (df["h_other"] > 0).any()
        else float("nan"),
    }
    for cause, k in Counter(df.loc[df["cls"] == "b_other_stop_not_exempt", "other_cause"]).items():
        stop_h[f"b_cause_{cause or 'none'}"] = float(k)
    return Fleet(
        fleet=name,
        unit_years=uy,
        n_units=n_units,
        n_openings=n_open,
        n_false_raw=int(mon["false"].sum()),
        n_false_exempt=len(df),
        n_labelled_episodes=len(b.ctx.scored),
        classes=counts,
        classes_per_unit_year={k: v / uy for k, v in counts.items()},
        low_wind_sensitivity=sens,
        dominant_part={k: int((df[PARTS].idxmax(axis=1) == k).sum()) for k in PARTS},
        margins=margins,
        by_unit=by_unit,
        dispersion=disp,
        baseline_units=base_units,
        stop_hours_median=stop_h,
        openings=[
            Opening(
                unit=r_.unit,
                day=str(r_.day.date()),
                cls=r_.cls,
                d=float(r_.d),
                x=float(r_.x),
                b=float(r_.b),
                e_med_kwh=float(r_.e_med),
            )
            for r_ in df.itertuples()
        ],
    )


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    return Result(fleets=[_fleet(n, c, sc, config) for n in config.fleets], seconds=time.time() - t0)
