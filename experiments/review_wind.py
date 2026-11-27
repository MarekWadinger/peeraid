# type: ignore
# ruff: noqa: E501, B023, E731
"""Review analyses B, C, D, E (dev), G, H, I on the three wind fleets (``review_analyses_prestatement.md``).

Frozen method = option A (outage on the rolling 90-day baseline, persistent on the frozen one). Everything else is a
labelled ablation built in ``review_core`` (on-delay, no-baseline) or the library's ``simple_rule`` (combined v6 rule).
Same folds, harness, exempt convention and matching as ``types_wind`` / ``split_baselines``. EXPLORATORY: every fleet
was seen before; nothing is tuned.
"""

import time

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import rule_xy, rule_xy_tickets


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

COMPETITORS = ("rule_xy", "rule_xy_1d", "rule_xy_major1d", "peers_leloux", "leloux_pub", "v2021")
PAIRS_C = ("rule_xy", "peers_leloux")
CURVE_GRID = sorted({*(float(v) for v in np.geomspace(0.06, 3.0, 60)), 0.5, 1.0})


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Ep(_S):
    unit: str
    onset: str
    end: str
    days: int
    prev_gap: int | None
    fault_days_in_data: int
    days_under_alarm: int
    alarm_run_days: int | None


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    n_mon_days: int
    n_outage_open_unfolded: int
    n_persistent_open_unfolded: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    episodes: list[Ep]
    rows: list[Row]
    checks: dict[str, bool]


class Result(ExperimentResult):
    fleets: list[Fleet]
    curve_grid: list[float]
    seconds: float


def _episodes_info(b, out) -> list[Ep]:
    """Per scored fault: gap to the previous labelled fault of the unit, days in the data, days under our open alarm and
    the length of the alarm run that starts at the first alarm day inside the fault (None if it runs to the data end)."""
    a = out[0].reindex(columns=b.ctx.units).fillna(False).astype(bool)
    idx = a.index
    res = []
    ey = b.ctx.ey
    for u, on, en in b.ctx.scored[["unit", "onset", "end"]].itertuples(index=False):
        prev = ey[(ey["unit"] == u) & (ey["end"] < on)]
        gap = int((on - prev["end"].max()).days) if len(prev) else None
        arr = a[u].to_numpy(dtype=bool) if u in a.columns else np.zeros(len(idx), dtype=bool)
        i0 = int(idx.searchsorted(on))
        i1 = int(idx.searchsorted(en, side="right"))  # exclusive
        v = arr[i0:i1]
        run = None
        if v.any():
            p = i0 + int(np.argmax(v))
            off = np.flatnonzero(~arr[p:])
            run = int(off[0]) if len(off) else None
        res.append(Ep(unit=str(u), onset=str(on.date()), end=str(en.date()), days=int((en - on).days) + 1, prev_gap=gap,
                      fault_days_in_data=int(len(v)), days_under_alarm=int(v.sum()), alarm_run_days=run))  # fmt: skip
    return res


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    g = c._jreal.GROUPS
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units, hist_end = b.ctx.units, b.fold.hist_end
        sim = rc.Sim(b)
        rows: list = []
        checks: dict[str, bool] = {}

        # reproduction check: Sim.episodes(on_delay=1, rolling) == library rolling outage type
        for d in (0.5, 0.8):
            lib = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=d, groups="string", outage_baseline="rolling",
                                      persistent_baseline="frozen")  # fmt: skip
            lib = lib[(lib["type"] == "outage")].sort_values(["unit", "open"]).reset_index(drop=True)
            mine = sim.episodes(d).sort_values(["unit", "open"]).reset_index(drop=True)
            checks[f"sim_equals_library_d{d}"] = bool(
                len(lib) == len(mine) and (lib["unit"] == mine["unit"]).all() and (lib["open"] == mine["open"]).all()
                and (lib["close"].fillna(pd.Timestamp("2100-01-01")) == mine["close"].fillna(pd.Timestamp("2100-01-01"))).all()
            )  # fmt: skip

        def ours(thr, k=1, baseline=True):
            return rc.out_of(c, b, sim.episodes(thr, k, baseline))

        # competitors at published settings
        methods = {m.name: m for m in c.methods()}
        v21 = _w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
        pub = {
            "rule_xy": methods["rule_xy"].nominal(b, c.PRIMARY_EPS),
            "peers_leloux": methods["peers_leloux"].nominal(b, c.PRIMARY_EPS),
            "leloux_pub": methods["leloux_pub"].nominal(b, c.PRIMARY_EPS),
            "rule_xy_1d": (
                rule_xy(b.ctx.hist, b.ctx.mon, threshold=None, y_major=1, groups=g, feature="Values"),
                rule_xy_tickets(b.ctx.hist, b.ctx.mon, threshold=None, y_major=1, groups=g, feature="Values"),
            ),
            "rule_xy_major1d": c._alarm_out(rule_xy(b.ctx.hist, b.ctx.mon, threshold=None, y=10_000, y_major=1, groups=g, feature="Values")),
            "v2021": c._alarm_out(c._units(b, v21)),
        }  # fmt: skip
        target = {}
        for nm in COMPETITORS:
            met = rc.add(rows, c, sc, b, nm, "published", pub[nm], under=True)
            target[nm] = int(met["n_false_exempt"])

        # our published rows
        o1 = ours(0.5)
        rc.add(rows, c, sc, b, "ours_1d", "published", o1, params={"d_big": 0.5})
        episodes = _episodes_info(b, o1)
        rc.add(rows, c, sc, b, "ours_3d", "published", ours(0.5, 3), params={"d_big": 0.5})
        rc.add(rows, c, sc, b, "trivial", "published", ours(0.5, 1, False), params={"thr": 0.5})
        full = unit_alarm_episodes(
            b.ctx.hist, b.ctx.mon, groups="string", outage_baseline="rolling", persistent_baseline="frozen"
        )
        full = full[full["unit"].isin(units)]
        mon = full[full["open"] >= hist_end]
        pers = rc.out_of(c, b, full[full["type"] == "persistent"])
        rc.add(rows, c, sc, b, "ours_persistent", "published", pers, params={"d_small": 0.05, "n": 7.0}, under=False)
        comb_pub = c._alarm_out(c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g)))
        rc.add(rows, c, sc, b, "combined_v6", "published", comb_pub, params={"d_big": 0.5, "d_small": 0.05})

        # B and D: matched rows
        variants = {
            "ours_1d": lambda x: ours(x),
            "ours_3d": lambda x: ours(x, 3),
            "trivial": lambda x: ours(x, 1, False),
        }
        for vname, mk in variants.items():
            for comp in COMPETITORS:
                x, n, ok, out = rc.match(c, sc, b, mk, target[comp], rc.BRACKET)
                rc.add(rows, c, sc, b, vname, f"matched:{comp}", out, knob=float(x), ok=ok,
                       params={"cut": float(x), "target_false_exempt": float(target[comp]), "realised_false_exempt": float(n)})  # fmt: skip

        # C: combined rule, only the outage cut moved (d_small 0.05) and the coupled v6 match
        for comp in PAIRS_C:
            mk = lambda x: c._alarm_out(c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_big=x)))  # noqa: E731
            x, n, ok, out = rc.match(c, sc, b, mk, target[comp], rc.BRACKET_EXT)
            rc.add(rows, c, sc, b, "combined_outcut", f"matched:{comp}", out, knob=float(x), ok=ok,
                   params={"d_big": float(x), "d_small": 0.05, "target_false_exempt": float(target[comp]), "realised_false_exempt": float(n)})  # fmt: skip
            mk2 = lambda x: c._alarm_out(
                c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_small=x, d_big=10.0 * x))
            )  # noqa: E731
            x2, n2, ok2, out2 = rc.match(c, sc, b, mk2, target[comp], rc.D_SMALL_BRACKET)
            rc.add(rows, c, sc, b, "combined_coupled", f"matched:{comp}", out2, knob=float(x2), ok=ok2,
                   params={"d_small": float(x2), "d_big": 10.0 * float(x2), "target_false_exempt": float(target[comp]), "realised_false_exempt": float(n2)})  # fmt: skip

        # H / I: extended bracket matched to Leloux, and the operating curve
        for comp in ("peers_leloux", "leloux_pub"):
            x, n, ok, out = rc.match(c, sc, b, lambda x: ours(x), target[comp], rc.BRACKET_EXT)
            rc.add(rows, c, sc, b, "ours_1d", f"matched_ext:{comp}", out, knob=float(x), ok=ok,
                   params={"cut": float(x), "target_false_exempt": float(target[comp]), "realised_false_exempt": float(n)})  # fmt: skip
        for d in CURVE_GRID:
            rc.add(rows, c, sc, b, "ours_1d", "curve", ours(d), knob=float(d), params={"d_big": float(d)}, under=False)

        fleets.append(Fleet(
            fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
            n_mon_days=len(b.ctx.mon.index), n_outage_open_unfolded=int((mon["type"] == "outage").sum()),
            n_persistent_open_unfolded=int((mon["type"] == "persistent").sum()), months=list(b.ctx.months),
            units=list(units), cell_years=sc.cell_years(b), episodes=episodes, rows=rows, checks=checks,
        ))  # fmt: skip
    return Result(fleets=fleets, curve_grid=CURVE_GRID, seconds=time.time() - t0)
