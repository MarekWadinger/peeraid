# type: ignore
# ruff: noqa: E501, B023
"""N1 of ``review28_prestatement.md``: competitors on their native 10-minute inputs (own power curve on own wind speed for
Papatheou and the duration rule, correlation-weighted neighbours for Leloux), matched symmetrically with our one-day
alarm and the daily-energy ports. EXPLORATORY (seen farms; the withheld Hill of Towie 2025 year is not loaded)."""

import time

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from anomalydetection import competitors as cp
from anomalydetection import datasets as ds
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import _condition, _hold, tickets_of_event_sets


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
tc, _sb, _w6, Row = rc.tc, rc._sb, rc._w6, rc.Row
BR = {
    "ours_1d": (0.06, 1.5),
    "papatheou_native": (0.3, 8.0),
    "papatheou_port": (0.3, 8.0),
    "rule_xy_native": (0.03, 1.0),
    "rule_xy": (0.03, 1.0),
    "leloux_native": (0.3, 8.0),
    "leloux_pub": (0.3, 8.0),
}
PUBLISHED = {
    "ours_1d": 0.5,
    "papatheou_native": 2.0,
    "papatheou_port": 2.0,
    "rule_xy_native": 0.2,
    "leloux_native": 3.0,
}
BIN, MIN_COVER, PER_DAY = 0.5, 0.8, 144


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    budgets_false: list[float] = [0.5, 1.0, 2.2, 3.3]
    budgets_open: list[float] = [2.0]
    # post hoc variant (not in the plan): at Hill of Towie drop power-limited 10-min periods of a ready turbine from the
    # native inputs, as a power-curve monitor filters curtailment; stopped periods stay in
    drop_power_limited: bool = False


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    rows: list[Row]
    curve_units: int  # turbines with a fitted power curve


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def scada(name: str, drop_power_limited: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """10-minute active power (kW) and wind speed (m/s), period start x unit, development years only."""
    if name == "hot":
        s = ds._hot_scada_roots([ds.EXTERNAL_DIR / ds.HOT_HELDOUT, ds.EXTERNAL_DIR], list(range(2016, 2025)))
        P, W = s["wtc_ActPower_mean"], s["wtc_AcWindSp_mean"]
        if drop_power_limited:  # lower setpoint of the period's start and end, as datasets._hot_daily
            ref = s["wtc_PowerRef_endvalue"]
            limit = ref.where(~(ref.shift(1) < ref), ref.shift(1))
            limited = (s["wtc_ScReToOp_timeon"] >= 600) & (limit < ds.HOT_RATED_KW)
            P, W = P.mask(limited), W.mask(limited)
        return P, W
    raw = ds._cubico_parts(ds.EXTERNAL_DIR, name, "scada", None)
    raw = raw[raw.drop(columns=["time", "turbine"]).notna().any(axis=1)]  # padded empty rows (as _cubico_energy)
    raw = raw.assign(time=pd.to_datetime(raw["time"]), unit=ds.CUBICO_FARMS[name] + "." + raw["turbine"])
    raw = raw.drop_duplicates(["time", "unit"], keep="last")
    return (raw.pivot(index="time", columns="unit", values=v).astype(float) for v in ("Power (kW)", "Wind speed (m/s)"))


def daily_native(P: pd.DataFrame, W: pd.DataFrame, hist_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """(q = E / Ê, daily energy E) per day x unit on gated, covered days; Ê from each turbine's history power curve."""
    P, W = P.align(W, join="inner")
    P = P.clip(lower=0.0)
    ok = P.notna() & W.notna()
    hist = P.index < hist_end
    expected = pd.DataFrame(np.nan, index=P.index, columns=P.columns)
    fitted = 0
    for u in P.columns:
        h = hist & ok[u].to_numpy() & (P[u].to_numpy() > 0)
        if h.sum() < 1000:
            continue
        b = np.floor(W[u].to_numpy()[h] / BIN)
        curve = pd.Series(P[u].to_numpy()[h]).groupby(b).agg(["median", "size"])
        curve = curve[curve["size"] >= 5]
        x, y = (curve.index.to_numpy() + 0.5) * BIN, curve["median"].to_numpy()
        expected[u] = np.interp(W[u].to_numpy(), x, y, left=0.0, right=y[-1])
        fitted += 1
    day = P.index.normalize()
    Ehat = (expected / 6).where(ok).groupby(day).sum(min_count=1)
    E = (P / 6).where(ok).groupby(day).sum(min_count=1)
    cover = ok.groupby(day).sum() >= MIN_COVER * PER_DAY
    fleet = Ehat.median(axis=1)
    gate = fleet >= fleet.rolling(30, min_periods=1).quantile(0.1)
    valid = cover & (Ehat > 0) & gate.to_numpy()[:, None]
    return (E / Ehat).where(valid), E.where(valid), fitted


class Native:
    """The three native methods on one fold; per-unit history fits are cached so a knob sweep is cheap."""

    def __init__(self, q: pd.DataFrame, E: pd.DataFrame, hist_idx: pd.Index, mon_idx: pd.Index, units: list[str]):
        self.q_h, self.q_m = q.reindex(index=hist_idx, columns=units), q.reindex(index=mon_idx, columns=units)
        self.mon_idx, self.units = mon_idx, units
        # Papatheou: GEV of the 7-day block maxima of the history deficit 1 - q (as competitors.papatheou_evs)
        self.gev = {}
        for u in units:
            dh = (1.0 - self.q_h[u]).to_numpy()
            chunks = [dh[j * 7 : (j + 1) * 7] for j in range(len(dh) // 7)]
            mx = np.array([np.nanmax(c) for c in chunks if np.isfinite(c).any()])
            if len(mx) < 3:
                continue
            try:
                if len(mx) < 8:
                    raise ValueError("too few blocks")
                self.gev[u] = ("gev", *stats.genextreme.fit(mx))
            except Exception:  # noqa: BLE001
                self.gev[u] = ("gumbel", *stats.gumbel_r.fit(mx))
        # Leloux: correlation-weighted mean of the other turbines' daily energy
        Eu = E.reindex(columns=units)
        Wt = Eu.reindex(hist_idx).corr(min_periods=60).clip(lower=0).fillna(0.0).to_numpy().copy()
        np.fill_diagonal(Wt, 0.0)
        Ev = Eu.to_numpy()
        M = ~np.isnan(Ev)
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = (np.nan_to_num(Ev) @ Wt.T) / (M.astype(float) @ Wt.T)
        s = pd.DataFrame(Ev / ref, index=Eu.index, columns=units)
        self.s_m = s.reindex(mon_idx)
        sh = s.reindex(hist_idx)
        self.s_centre, self.s_sigma = sh.median(), sh.std()

    def papatheou(self, t: float) -> pd.DataFrame:
        level = (1.0 - 10.0 ** (-t)) ** 7
        out = pd.DataFrame(False, index=self.mon_idx, columns=self.units)
        for u, (kind, *p) in self.gev.items():
            limit = float((stats.genextreme if kind == "gev" else stats.gumbel_r).ppf(level, *p))
            if np.isfinite(limit):
                out[u] = (1.0 - self.q_m[u]).fillna(-np.inf) > limit
        return out

    def duration(self, x: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Minor and major rule apart (published event sets), as ``peer.rule_xy_split``."""
        r = self.q_m - 1.0
        valid = r.notna()
        return _hold(_condition(r.lt(-x), valid), 7), _hold(_condition(r.lt(-2 * x), valid), 3)

    def leloux(self, k: float) -> pd.DataFrame:
        return (self.s_m < self.s_centre - k * self.s_sigma).fillna(False)


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        units = list(b.ctx.units)
        P, W = scada(name, config.drop_power_limited)
        q, E, fitted = daily_native(P, W, b.ctx.hist.index[-1] + pd.Timedelta(days=1))
        nat = Native(q, E, b.ctx.hist.index, b.ctx.mon.index, units)
        methods = {m.name: m for m in c.methods()}

        def wrap(frame):
            return c._alarm_out(c._units(b, frame.astype(bool)))

        def wrap_events(minor, major):
            fr = [c._units(b, f.astype(bool)) for f in (minor, major)]
            return fr[0] | fr[1], tickets_of_event_sets(fr)

        make = {
            "ours_1d": lambda x: rc.out_of(c, b, sim.episodes(x, 1)),
            "papatheou_native": lambda x: wrap(nat.papatheou(x)),
            "papatheou_port": lambda x: wrap(
                cp.papatheou_evs(b.ctx.hist, b.ctx.mon, alpha=10.0 ** (-x), groups="fleet")
            ),
            "rule_xy_native": lambda x: wrap_events(*nat.duration(x)),
            "rule_xy": lambda x: methods["rule_xy"].knob(b, c.PRIMARY_EPS, x),
            "leloux_native": lambda x: wrap(nat.leloux(x)),
            "leloux_pub": lambda x: methods["leloux_pub"].knob(b, c.PRIMARY_EPS, x),
        }
        rows: list = []
        for nm in ("rule_xy", "leloux_pub"):
            rc.add(rows, c, sc, b, nm, "published", methods[nm].nominal(b, c.PRIMARY_EPS), under=False)
        for nm, x in PUBLISHED.items():
            rc.add(rows, c, sc, b, nm, "published", make[nm](x), knob=x, under=False)
        uy = float(b.ctx.unit_years)
        for kind, budgets in (("false", config.budgets_false), ("open", config.budgets_open)):
            for B in budgets:
                target = int(round(B * uy))
                for nm, mk in make.items():
                    outs, counts = {}, {}

                    def count(x, mk=mk, outs=outs, counts=counts, kind=kind):
                        if x not in outs:
                            outs[x] = mk(x)
                            counts[x] = rc.false_count(c, sc, b, outs[x]) if kind == "false" else int(len(outs[x][1]))
                        return counts[x]

                    x, n = tc.match_count(count, target, BR[nm])
                    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
                    rc.add(rows, c, sc, b, nm, f"{kind}{B}", outs[x], knob=float(x), ok=ok, under=False,
                           params={"knob": float(x), "target": float(target), "realised": float(n), "budget": float(B)})  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=uy, n_episodes=len(b.ctx.scored),
                            months=list(b.ctx.months), units=units, cell_years=sc.cell_years(b), rows=rows,
                            curve_units=fitted))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
