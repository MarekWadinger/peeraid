# type: ignore
# ruff: noqa: E501, B023, E731
"""E4 of ``decoupling_prestatement.md``: the withheld Hill of Towie 2025 year re-scored with fleet-wide folding ON.

Option A frozen (outage rolling, lasting loss frozen; D_big 0.5, D_small 0.05, n 7; history 2024, scored 2025), exactly the
fold and harness of ``withheld_hot2025``. Folding as deployed: ``fleet_wide_events`` on the monitored outage and lasting-loss
openings (share 0.3); of the unit alarms folded into one event only the FIRST opening (earliest day, then unit order) is kept, the
other folded unit alarms (whole episodes) are dropped from the outage alarm frame. Rows: ours outage unfolded / folded at 0.5, and
at the cut matched to ``rule_xy``'s exempt false count (bisection 0.06-1.5, folding applied at every cut), ``rule_xy`` at its published setting.
Descriptive; the P2 verdict of the withheld pre-registration is not changed.
"""

import time

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import fleet_wide_events, unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _load(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


wh = _load("withheld_hot2025")
rc = _load("review_core")
tc, _sb, Row = rc.tc, rc._sb, rc.Row
SHARE = 0.3


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    scored_root: str = "heldout_hot_2025"


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Result(ExperimentResult):
    n_units: int
    units: list[str]
    months: list[str]
    n_episodes: int
    unit_years: float
    n_events: int
    n_folded_openings: int
    n_dropped_outage_openings: int
    n_outage_openings: int
    rows: list[Row]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=wh.build_fold(c, wh.Config(history_year=config.history_year, scored_year=config.scored_year, history_root=config.history_root, scored_root=config.scored_root)))  # fmt: skip
    units, hist_end = b.ctx.units, b.fold.hist_end
    stats = {}

    def episodes(k):
        ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=0.5 * k, d_small=0.05, groups="string",
                                 outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
        return ep[ep["unit"].isin(units)]

    def out(d_big, fold):
        ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=d_big, d_small=0.05, groups="string",
                                 outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
        ep = ep[ep["unit"].isin(units)].reset_index(drop=True)
        drop = pd.Series(False, index=ep.index)
        if fold:
            mon = ep[ep["open"] >= hist_end]
            events, folded = fleet_wide_events(mon, list(units), groups="string", share=SHARE)
            stats["events"], stats["folded"] = len(events), len(folded)
            keep_first = set()
            for _, e in events.iterrows():
                m = folded[
                    (folded["group"] == e["group"]) & (folded["open"] >= e["open"]) & (folded["open"] < e["close"])
                ]
                m = m.sort_values(["open", "unit", "type"])
                if len(m):
                    keep_first.add((m.iloc[0]["unit"], m.iloc[0]["open"], m.iloc[0]["type"]))
            fkeys = set(zip(folded["unit"], folded["open"], folded["type"], strict=True))
            drop = pd.Series([(u, o, t) in fkeys and (u, o, t) not in keep_first for u, o, t in zip(ep["unit"], ep["open"], ep["type"], strict=True)], index=ep.index)  # fmt: skip
            stats["dropped_outage"] = int((drop & (ep["type"] == "outage")).sum())
            stats["outage_openings"] = int(((ep["type"] == "outage") & (ep["open"] >= hist_end)).sum())
        ep = ep[(ep["type"] == "outage") & ~drop]
        return rc.out_of(c, b, ep)

    rows: list = []
    methods = {m.name: m for m in c.methods()}
    rxy = methods["rule_xy"].nominal(b, c.PRIMARY_EPS)
    target = int(rc.add(rows, c, sc, b, "rule_xy", "published", rxy, under=False)["n_false_exempt"])
    rc.add(rows, c, sc, b, "ours_unfolded", "published", out(0.5, False), params={"d_big": 0.5}, under=False)
    rc.add(rows, c, sc, b, "ours_folded", "published", out(0.5, True), params={"d_big": 0.5}, under=False)
    for name, fold in (("ours_unfolded", False), ("ours_folded", True)):
        x, n, ok, o = rc.match(c, sc, b, lambda x: out(x, fold), target, rc.BRACKET)
        rc.add(rows, c, sc, b, name, "matched:rule_xy", o, knob=float(x), ok=ok, under=False,
               params={"cut": float(x), "target_false_exempt": float(target), "realised_false_exempt": float(n)})  # fmt: skip
    out(0.5, True)  # stats at the published cut
    return Result(n_units=len(units), units=list(units), months=list(b.ctx.months), n_episodes=len(b.ctx.scored),
                  unit_years=float(b.ctx.unit_years), n_events=stats["events"], n_folded_openings=stats["folded"],
                  n_dropped_outage_openings=stats["dropped_outage"], n_outage_openings=stats["outage_openings"], rows=rows,
                  seconds=time.time() - t0)  # fmt: skip
