# type: ignore
# ruff: noqa: E501, B023, E731
"""C1 of ``review6_prestatement.md``: our separate alarms (decoupled, k = 1) against our combined single alarm with both cuts scaled by one
factor k so that its total exempt false openings match the separate monitor's own total. Same harness as ``decoupling_wind``.
"""

import time

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import rule_xy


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
K_BRACKET = (0.1, 8.0)
X_BRACKET = (0.02, 0.49)


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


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
    lost_energy: list[float]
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
        sim = rc.Sim(b)
        rows: list = []

        def ours(thr, k=1):
            return rc.out_of(c, b, sim.episodes(thr, k))

        def major_only(x):
            return c._alarm_out(
                rule_xy(b.ctx.hist, b.ctx.mon, threshold=x, y=10_000, y_major=3, groups=g, feature="Values")
            )

        def dec_out(k):
            ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=0.5 * k, d_small=0.05 * k, groups="string",
                                     outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
            ep = ep[ep["unit"].isin(units)]
            fr = [
                c._units(b, tc.alarm_frame(ep[ep["type"] == t], b.ctx.mon.index, units))
                for t in ("outage", "persistent")
            ]
            tk = pd.concat([c._jam.as_tickets(f) for f in fr], ignore_index=True).sort_values(
                ["unit", "open"], ignore_index=True
            )
            return fr[0] | fr[1], tk

        def comb_out(k):
            return c._alarm_out(
                c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_big=0.5 * k, d_small=0.05 * k))
            )

        def reflash_out(k):
            """Combined alarm plus reflash notifications (added after the pre-statement): an outage-type opening (rolling baseline,
            cut 0.5 k) while the combined alarm is already open is an extra opening (one-day ticket); the alarm stays open."""
            A = c._units(b, sc.simple_alarms(b.ctx.hist, b.ctx.mon, g, d_big=0.5 * k, d_small=0.05 * k))
            tk = c._jam.as_tickets(A)
            have = set(zip(tk["unit"], tk["open"], strict=True))
            ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=0.5 * k, d_small=0.05 * k, groups="string",
                                     outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
            ep = ep[(ep["type"] == "outage") & ep["unit"].isin(units)]
            rows = [(u, o, o) for u, o in zip(ep["unit"], ep["open"], strict=True)
                    if o in A.index and u in A.columns and bool(A.loc[o, u]) and (u, o) not in have]  # fmt: skip
            extra = pd.DataFrame(rows, columns=["unit", "open", "close"])
            return A, pd.concat([tk, extra], ignore_index=True).sort_values(["unit", "open"], ignore_index=True)

        sep = rc.add(rows, c, sc, b, "decoupled", "published", dec_out(1.0), params={"k": 1.0})
        tgt = int(sep["n_false_exempt"])
        rc.add(rows, c, sc, b, "combined", "published", comb_out(1.0), params={"k": 1.0})
        x, n, ok, out = rc.match(c, sc, b, comb_out, tgt, K_BRACKET)
        rc.add(rows, c, sc, b, "combined", "matched:decoupled", out, knob=float(x), ok=ok,
               params={"k": float(x), "target_false_exempt": float(tgt), "realised_false_exempt": float(n)})  # fmt: skip
        lost = b.fold.lost
        sc_ep = b.ctx.scored
        lost_energy = [float(lost.loc[o:e, u].sum()) if u in lost.columns else 0.0
                       for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False)]  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep),
                            months=list(b.ctx.months), units=list(units), cell_years=sc.cell_years(b),
                            lost_energy=lost_energy, rows=rows))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
