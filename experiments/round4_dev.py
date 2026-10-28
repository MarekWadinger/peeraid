# type: ignore
# ruff: noqa: E501, B023
"""Round-4 analyses L3, L4, L7, L8, L9 on the three wind development farms (``research/results/review_round4.md``).

L3: ours 1-day and ours 3-day matched to each competitor on total openings and on raw false openings (the exempt match is
``review_wind``); L4 / L8: per-fault table of ours 1-day at the published cut and at rule_xy's exempt count; L7: folding;
L9: data alarms, slow-loss lines, fleet-wide events. POST HOC, EXPLORATORY; option A frozen, nothing tuned.
"""

import time

import numpy as np

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("round4_core.py")
    spec = importlib.util.spec_from_file_location("experiments.round4_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r4 = _core()
rc, _sb, _w6, Row = r4.rc, r4._sb, r4._w6, r4.Row
COMPETITORS = ("rule_xy", "leloux_pub", "peers_leloux", "v2021")


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


class Fleet(r4._S):
    fleet: str
    n_units: int
    unit_years: float
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    published_counts: dict[str, dict[str, int]]
    rows: list[Row]
    faults: dict[str, list[r4.FaultInfo]]
    workload: r4.Workload
    folded_row: Row
    folded_lenient: dict[str, int]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units = b.ctx.units
        sim = rc.Sim(b)
        rows: list = []

        def ours(thr, k=1):
            return rc.out_of(c, b, sim.episodes(thr, k, True))

        methods = {m.name: m for m in c.methods()}
        v21 = _w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
        pub = {
            "rule_xy": methods["rule_xy"].nominal(b, c.PRIMARY_EPS),
            "peers_leloux": methods["peers_leloux"].nominal(b, c.PRIMARY_EPS),
            "leloux_pub": methods["leloux_pub"].nominal(b, c.PRIMARY_EPS),
            "v2021": c._alarm_out(c._units(b, v21)),
        }
        counts = {nm: r4.counts_of(c, sc, b, pub[nm]) for nm in COMPETITORS}
        for nm in COMPETITORS:
            rc.add(rows, c, sc, b, nm, "published", pub[nm], under=False)
        faults: dict[str, list] = {}

        # published cut
        o_pub = ours(0.5)
        rc.add(rows, c, sc, b, "ours_1d", "published", o_pub, params={"d_big": 0.5}, under=False)
        faults["ours_1d|published"] = r4.fault_info(
            b, sim, o_pub, 0.5, np.asarray(rows[-1].episodes["det"], dtype=bool)
        )
        # L3 matches (and the exempt match to rule_xy for L4 / L8, which reproduces review_wind)
        for kind in ("total", "raw", "exempt"):
            for vname, k in (("ours_1d", 1), ("ours_3d", 3)):
                for comp in COMPETITORS:
                    if (
                        kind == "exempt"
                        and not (vname == "ours_1d" and comp == "rule_xy")
                        and not (vname == "ours_3d" and comp == "rule_xy")
                    ):
                        continue
                    x, n, ok, out = r4.match_on(c, sc, b, lambda x: ours(x, k), counts[comp][kind], rc.BRACKET, kind)
                    rc.add(rows, c, sc, b, vname, f"matched_{kind}:{comp}", out, knob=float(x), ok=ok,
                           params={"cut": float(x), "target": float(counts[comp][kind]), "realised": float(n),
                                   **{f"realised_{kk}": float(vv) for kk, vv in r4.counts_of(c, sc, b, out).items()}}, under=False)  # fmt: skip
                    if kind == "exempt" and vname == "ours_1d":
                        faults["ours_1d|matched_exempt:rule_xy"] = r4.fault_info(
                            b, sim, out, x, np.asarray(rows[-1].episodes["det"], dtype=bool)
                        )

        # L7 folding sensitivity at the published cut
        out_f, lenient = r4.folded_variants(c, sc, b, units, lambda ep: rc.out_of(c, b, ep))
        # note: published option A outage episodes from the library (== Sim at 0.5, checked in review_wind)
        rc.add(rows, c, sc, b, "ours_1d", "published_folded", out_f, params={"d_big": 0.5}, under=False)
        folded_row = rows.pop()
        wl = r4.workload(b, units)
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), months=list(b.ctx.months),
                            units=list(units), cell_years=sc.cell_years(b), published_counts=counts, rows=rows,
                            faults=faults, workload=wl, folded_row=folded_row, folded_lenient=lenient))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
