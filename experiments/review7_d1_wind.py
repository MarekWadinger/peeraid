# type: ignore
# ruff: noqa: E501, B023, E731
"""D1 (wind) of ``review7_prestatement.md``: separate outputs, combined single alarm and combined + reflash with their cuts set
separately at each exempt false-opening budget B per turbine-year (all openings of the design counted).

Step 1: alert cut (d_small, log bisection over 0.002-0.5) so that the lasting-loss alert ALONE raises B/2 exempt false openings.
Step 2: d_small fixed, outage cut d_big (log bisection 0.06-1.5) so that the design's total reaches B. Same harness as
``review6_c1`` (``review_core`` helpers); a design whose realised count is outside 0.8-1.25 of the target is ``ok`` False
("not reachable"). Targets are rounded counts B * unit_years per farm.
"""

import time

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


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
D_SMALL_BRACKET = (0.002, 0.5)
D_BIG_BRACKET = (0.06, 1.5)


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    budgets: list[float] = [0.5, 1.0, 2.2, 3.3, 8.0]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    g = c._jreal.GROUPS
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units = b.ctx.units
        uy = float(b.ctx.unit_years)
        rows: list = []
        cache: dict = {}

        def eps(db, ds):
            key = (round(db, 12), round(ds, 12))
            if key not in cache:
                ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=db, d_small=ds, groups="string",
                                         outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
                cache[key] = ep[ep["unit"].isin(units)]
            return cache[key]

        def frames(db, ds):
            ep = eps(db, ds)
            return [
                c._units(b, tc.alarm_frame(ep[ep["type"] == t], b.ctx.mon.index, units))
                for t in ("outage", "persistent")
            ]

        def alert_out(ds):
            f = frames(1.5, ds)[1]
            return f, c._jam.as_tickets(f)

        def sep_out(db, ds):
            fr = frames(db, ds)
            tk = pd.concat([c._jam.as_tickets(f) for f in fr], ignore_index=True).sort_values(
                ["unit", "open"], ignore_index=True
            )
            return fr[0] | fr[1], tk

        def comb_a(db, ds):
            return c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_big=db, d_small=ds))

        def comb_out(db, ds):
            return c._alarm_out(comb_a(db, ds))

        def reflash_out(db, ds):
            A = comb_a(db, ds)
            tk = c._jam.as_tickets(A)
            have = set(zip(tk["unit"], tk["open"], strict=True))
            ep = eps(db, ds)
            ep = ep[ep["type"] == "outage"]
            r = [(u, o, o) for u, o in zip(ep["unit"], ep["open"], strict=True)
                 if o in A.index and u in A.columns and bool(A.loc[o, u]) and (u, o) not in have]  # fmt: skip
            extra = pd.DataFrame(r, columns=["unit", "open", "close"])
            return A, pd.concat([tk, extra], ignore_index=True).sort_values(["unit", "open"], ignore_index=True)

        designs = {"separate": sep_out, "combined": comb_out, "reflash": reflash_out}
        for B in config.budgets:
            T = int(round(B * uy))
            Ta = int(round(B / 2 * uy))
            ds, na, oka, _ = rc.match(c, sc, b, alert_out, Ta, D_SMALL_BRACKET)
            for dname, fn in designs.items():
                x, n, ok, out = rc.match(
                    c, sc, b, lambda xx: fn(xx, ds), T, (max(D_BIG_BRACKET[0], 1.001 * ds), D_BIG_BRACKET[1])
                )
                rc.add(rows, c, sc, b, dname, f"B{B}", out, knob=float(x), ok=bool(ok),
                       params={"budget": B, "d_small": float(ds), "d_big": float(x), "target": float(T), "realised": float(n),
                               "alert_target": float(Ta), "alert_realised": float(na), "alert_ok": float(bool(oka))})  # fmt: skip
        sc_ep = b.ctx.scored
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=uy, n_episodes=len(sc_ep), months=list(b.ctx.months),
                            units=list(units), rows=rows))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
