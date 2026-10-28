# type: ignore
# ruff: noqa: E501, B023
"""Round-4 L1 (and L8 / L9 on the withheld year): POST HOC addition on the already scored Hill of Towie 2025 fold.

Same fold, labels and competitors as ``withheld_hot2025`` (read through its ``build_fold``; the verdicts of that run are not
recomputed). Ours 1-day and 3-day trigger matched to rule_xy's exempt false-alarm count. EXPLORATORY.
"""

import time

import numpy as np

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _load(name):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r4 = _load("round4_core")
_w = _load("withheld_hot2025")
rc, _sb, Row = r4.rc, r4._sb, r4.Row
COMPETITORS = ("rule_xy", "peers_leloux", "v2021")


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025


class Episode(r4._S):
    unit: str
    onset: str
    end: str
    days: int


class Result(ExperimentResult):
    units: list[str]
    months: list[str]
    unit_years: float
    cell_years: list[list[float]]
    scored_episodes: list[Episode]
    published_counts: dict[str, dict[str, int]]
    rows: list[Row]
    faults: dict[str, list[r4.FaultInfo]]
    workload: r4.Workload
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    wcfg = _w.Config(history_year=config.history_year, scored_year=config.scored_year)
    b = c.Bench("hot", fold=_w.build_fold(c, wcfg))
    units = b.ctx.units
    sim = rc.Sim(b)
    rows: list = []
    methods = {m.name: m for m in c.methods()}
    v21 = _w._w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
    pub = {"rule_xy": methods["rule_xy"].nominal(b, c.PRIMARY_EPS), "peers_leloux": methods["peers_leloux"].nominal(b, c.PRIMARY_EPS),
           "v2021": c._alarm_out(c._units(b, v21))}  # fmt: skip
    counts = {nm: r4.counts_of(c, sc, b, pub[nm]) for nm in COMPETITORS}
    for nm in COMPETITORS:
        rc.add(rows, c, sc, b, nm, "published", pub[nm], under=False)
    faults = {}
    for vname, k in (("ours_1d", 1), ("ours_3d", 3)):
        o = rc.out_of(c, b, sim.episodes(0.5, k, True))
        rc.add(rows, c, sc, b, vname, "published", o, params={"d_big": 0.5}, under=False)
        for comp in COMPETITORS:
            x, n, ok, out = rc.match(
                c, sc, b, lambda x: rc.out_of(c, b, sim.episodes(x, k, True)), counts[comp]["exempt"], rc.BRACKET
            )
            rc.add(rows, c, sc, b, vname, f"matched_exempt:{comp}", out, knob=float(x), ok=ok,
                   params={"cut": float(x), "target": float(counts[comp]["exempt"]), "realised": float(n)}, under=False)  # fmt: skip
            if vname == "ours_1d" and comp == "rule_xy":
                faults["ours_1d|matched_exempt:rule_xy"] = r4.fault_info(
                    b, sim, out, x, np.asarray(rows[-1].episodes["det"], dtype=bool)
                )
        if vname == "ours_1d":
            faults["ours_1d|published"] = r4.fault_info(
                b, sim, o, 0.5, np.asarray(rows[-1 - len(COMPETITORS)].episodes["det"], dtype=bool)
            )
    sc_ep = b.ctx.scored
    eps = [Episode(unit=u, onset=str(o.date()), end=str(e.date()), days=int((e - o).days) + 1)
           for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False)]  # fmt: skip
    return Result(units=list(units), months=list(b.ctx.months), unit_years=float(b.ctx.unit_years), cell_years=sc.cell_years(b),
                  scored_episodes=eps, published_counts=counts, rows=rows, faults=faults, workload=r4.workload(b, units),
                  seconds=time.time() - t0)  # fmt: skip
