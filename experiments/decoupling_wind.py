# type: ignore
# ruff: noqa: E501, B023, E731
"""E2, E3 and E5 of ``decoupling_prestatement.md`` on the three wind fleets (Hill of Towie, Penmanshiel, Kelmarsh).

Same folds, harness, strict credit (a NEW opening in [onset, end + 2 d]), exempt-stop convention and log-bisection matching as
``review_wind`` (``review_core`` helpers); competitors at their published settings. Rows (all via ``review_core.add``):

- E2: ``rule_xy`` published (its ``n_start_open`` is the share of fault stops that begin under an open duration-rule alarm);
  ``rule_xy_major`` published (major channel alone, 0.6 for 3 d) and ``rule_xy_major`` matched to ``rule_xy``'s exempt false count
  (threshold x moved: major cut 1 - 2 x, bracket 0.02-0.49).
- E3: ``combined`` (``sc.simple_alarms``, one alarm) and ``decoupled`` (outage on the rolling + lasting loss on the frozen baseline,
  both running; tickets = the openings of each type) with both cuts scaled by one factor k (outage 0.5 k, lasting loss 0.05 k,
  bracket 0.1-8), matched on ALL exempt false openings to ``rule_xy``'s count; also at k = 1 (published).
- E3 variant ``combined_reflash`` (added after the pre-statement, before any result): combined plus reflash notifications.
- E5: ours outage (``review_core.Sim``, option A) at 1 d matched to ``rule_xy`` and to ``leloux_pub`` (n = 1 per-test rule) and the 3-day
  variant matched to ``rule_xy``, as in ``review_wind`` (bracket 0.06-1.5); ``lost_energy`` per scored fault for the energy-weighted recall.
EXPLORATORY in the sense of the pre-statement: no setting is tuned after seeing results.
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
        methods = {m.name: m for m in c.methods()}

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

        pub_rxy = methods["rule_xy"].nominal(b, c.PRIMARY_EPS)
        pub_lel = methods["leloux_pub"].nominal(b, c.PRIMARY_EPS)
        t_rxy = int(rc.add(rows, c, sc, b, "rule_xy", "published", pub_rxy, under=True)["n_false_exempt"])
        t_lel = int(rc.add(rows, c, sc, b, "leloux_pub", "published", pub_lel, under=True)["n_false_exempt"])
        rc.add(rows, c, sc, b, "rule_xy_major", "published", major_only(0.2), params={"x": 0.2})
        rc.add(rows, c, sc, b, "ours_1d", "published", ours(0.5), params={"d_big": 0.5})
        rc.add(rows, c, sc, b, "combined", "published", comb_out(1.0), params={"k": 1.0})
        rc.add(rows, c, sc, b, "decoupled", "published", dec_out(1.0), params={"k": 1.0})
        rc.add(rows, c, sc, b, "combined_reflash", "published", reflash_out(1.0), params={"k": 1.0})

        def matched(method, mode, mk, target, bracket, key):
            x, n, ok, out = rc.match(c, sc, b, mk, target, bracket)
            rc.add(rows, c, sc, b, method, mode, out, knob=float(x), ok=ok,
                   params={key: float(x), "target_false_exempt": float(target), "realised_false_exempt": float(n)})  # fmt: skip

        matched("rule_xy_major", "matched:rule_xy", major_only, t_rxy, X_BRACKET, "x")  # E2
        matched("combined", "matched:rule_xy", comb_out, t_rxy, K_BRACKET, "k")  # E3
        matched("decoupled", "matched:rule_xy", dec_out, t_rxy, K_BRACKET, "k")  # E3
        matched(
            "combined_reflash", "matched:rule_xy", reflash_out, t_rxy, K_BRACKET, "k"
        )  # E3 variant (added after the pre-statement)
        matched("ours_1d", "matched:rule_xy", lambda x: ours(x), t_rxy, rc.BRACKET, "cut")  # E5
        matched("ours_1d", "matched:leloux_pub", lambda x: ours(x), t_lel, rc.BRACKET, "cut")  # E5
        matched("ours_3d", "matched:rule_xy", lambda x: ours(x, 3), t_rxy, rc.BRACKET, "cut")  # E5

        lost = b.fold.lost
        sc_ep = b.ctx.scored
        lost_energy = [float(lost.loc[o:e, u].sum()) if u in lost.columns else 0.0
                       for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False)]  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep),
                            months=list(b.ctx.months), units=list(units), cell_years=sc.cell_years(b),
                            lost_energy=lost_energy, rows=rows))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
