# type: ignore
# ruff: noqa: E501, B023
"""Round-5 analyses M1, M2, M3 on the three wind development farms (``research/results/review_round5.md``). POST HOC, EXPLORATORY.

Cuts of ours_1d / ours_3d matched to rule_xy's exempt false count are read from the stored clean ``round4_dev`` run and the
matched detections are checked against it. M1: deficit days of each stop; M2: ``leloux_pub`` published; M3: sub-classes of
the class-(iii) misses of L4 (day-level validity and relative energy).
"""

import time

import numpy as np

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import _simulate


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
rs = r4.sibling("review_summarise")
FULL_DOWN = 0.10
B_LOW = -0.4


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    # None: cuts matched to the duration rule's count, from round4_dev. A number: the cuts R1 (review26_r1) matched to that
    # many exempt false alarms per turbine-year.
    budget_false: float | None = None


class Fault(r4._S):
    unit: str
    onset: str
    end: str
    days: int
    n_valid_days: int
    n_def_c3: int
    n_def_c1: int
    det_1d: bool
    det_3d: bool
    miss_class_l4: str | None
    m3_class: str | None
    n_removed_in_w: int
    n_fully_down_in_w: int
    min_share_in_w: float | None
    b_at_onset: float | None


class Fleet(r4._S):
    fleet: str
    n_units: int
    months: list[str]
    unit_years: float
    cut_1d: float
    cut_3d: float
    rows: list[Row]
    faults: list[Fault]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def _nz(v):
    return None if v is None or not np.isfinite(v) else float(v)


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    stored = {f["fleet"]: f for f in rs.latest("round4_dev")["fleets"]}
    B = config.budget_false
    cut_src = stored if B is None else {f["fleet"]: f for f in rs.latest("review26_r1")["fleets"]}
    src_mode = "matched_exempt:rule_xy" if B is None else f"false{B}"
    mode = "matched_exempt:rule_xy" if B is None else f"matched_exempt:{B:g}"
    out_f = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units = b.ctx.units
        sim = rc.Sim(b)
        srows = {(r["method"], r["mode"]): r for r in stored[name]["rows"]}
        crows = {(r["method"], r["mode"]): r for r in cut_src[name]["rows"]}
        k1 = crows[("ours_1d", src_mode)]
        k3 = crows[("ours_3d", src_mode)]
        c1, c3 = float(k1["knob"]), float(k3["knob"])
        rows: list = []
        o1 = rc.out_of(c, b, sim.episodes(c1, 1, True))
        rc.add(rows, c, sc, b, "ours_1d", mode, o1, knob=c1, ok=k1["ok"], under=False)
        o3 = rc.out_of(c, b, sim.episodes(c3, 3, True))
        rc.add(rows, c, sc, b, "ours_3d", mode, o3, knob=c3, ok=k3["ok"], under=False)
        methods = {m.name: m for m in c.methods()}
        rc.add(rows, c, sc, b, "leloux_pub", "published", methods["leloux_pub"].nominal(b, c.PRIMARY_EPS), under=False)
        for r in rows[:2]:  # reproduction of the stored matched rows
            s = crows[(r.method, src_mode)]
            if (
                r.metrics["n_detected"] != s["metrics"]["n_detected"]
                or r.metrics["n_false_exempt"] != s["metrics"]["n_false_exempt"]
            ):
                raise RuntimeError(f"{name} {r.method}: matched row differs from the stored run it takes its cut from")
        sp = srows[("leloux_pub", "published")]
        if abs(rows[2].metrics["recall"] - sp["metrics"]["recall"]) > 1e-12:
            raise RuntimeError("leloux_pub differs from stored")
        det1 = np.asarray(rows[0].episodes["det"], dtype=bool)
        det3 = np.asarray(rows[1].episodes["det"], dtype=bool)
        info = r4.fault_info(b, sim, o1, c1, det1)
        bl = _simulate(sim.d, sim.n_hist, 90, 0.5, 0.05, 7, freeze=False)[3]
        idx = sim.index
        valid_all = ~np.isnan(sim.x) & sim.en
        faults = []
        for k, (u, on, en, dur) in enumerate(
            b.ctx.scored[["unit", "onset", "end"]]
            .assign(dur=lambda d: (d["end"] - d["onset"]).dt.days + 1)
            .itertuples(index=False)
        ):
            j = sim.cols.index(u)
            w = (idx >= on) & (idx <= en)
            v = valid_all[w, j]
            xw = sim.x[w, j]
            share = (1 + sim.d[w, j]) / (1 + bl[w, j])
            n_def3 = int((v & (xw < -c3)).sum())
            n_def1 = int((v & (xw < -c1)).sum())
            removed = int((~v).sum())
            fdown = int((v & (share < FULL_DOWN)).sum())
            mn = _nz(np.nanmin(np.where(v, share, np.nan))) if v.any() else None
            pos = int(np.searchsorted(idx, on))
            bo = bl[pos, j] if pos < len(idx) else np.nan
            if not np.isfinite(bo):
                prev = np.flatnonzero(np.isfinite(bl[:pos, j]))
                bo = bl[prev[-1], j] if len(prev) else np.nan
            m3 = None
            if info[k].miss_class == "iii_x_above_cut":
                if np.isfinite(bo) and bo < B_LOW:
                    m3 = "c_low_baseline"
                elif v.any() and removed >= 1 and fdown == 0:
                    m3 = "a_removed_days_rest_partly_down"
                elif v.any() and removed == 0 and fdown == 0:
                    m3 = "b_all_days_partly_down"
                else:
                    m3 = "d_other"
            faults.append(Fault(unit=str(u), onset=str(on.date()), end=str(en.date()), days=int(dur), n_valid_days=int(v.sum()),
                                n_def_c3=n_def3, n_def_c1=n_def1, det_1d=bool(det1[k]), det_3d=bool(det3[k]),
                                miss_class_l4=info[k].miss_class, m3_class=m3, n_removed_in_w=removed, n_fully_down_in_w=fdown,
                                min_share_in_w=mn, b_at_onset=_nz(bo)))  # fmt: skip
        out_f.append(Fleet(fleet=name, n_units=len(units), months=list(b.ctx.months), unit_years=float(b.ctx.unit_years),
                           cut_1d=c1, cut_3d=c3, rows=rows, faults=faults))  # fmt: skip
    return Result(fleets=out_f, seconds=time.time() - t0)
