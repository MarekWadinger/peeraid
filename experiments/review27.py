# type: ignore
# ruff: noqa: E501, B023
"""``review27_prestatement.md``: P1 prospective matching (parameter set on year y, scored on y + 1) and P2 threshold selection
inside the bootstrap. Each method's single parameter runs over a 61-point grid; openings and detections are kept per grid value
so that counts and recall can be formed for any year or bootstrap draw. EXPLORATORY (seen farms; withheld year not loaded)."""

import time

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.blockboot import percentile_interval, stratified_counts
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
_sb, _w6 = rc._sb, rc._w6
BR = {"ours_1d": (0.06, 1.5), "ours_3d": (0.06, 1.5), "rule_xy": (0.03, 1.0), "leloux_pub": (0.3, 8.0)}
PAIRS = [("ours_1d", "ours_3d"), ("ours_1d", "rule_xy"), ("ours_1d", "leloux_pub")]


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    grid_points: int = 61
    n_boot: int = 2000
    min_year_fraction: float = 0.5
    budgets_false: list[float] = [0.5, 1.0, 2.2, 3.3]
    budgets_open: list[float] = [2.0]
    forward_false: list[float] = [2.2]
    forward_open: list[float] = [2.0]


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    analysis: str  # P1 | P2 | P2_fixed
    kind: str  # false | open
    budget: float
    item: str  # method or "a-b"
    value: float
    lo: float | None = None
    hi: float | None = None
    rate: float | None = None  # realised count per turbine-year (P1, scored years)


class Result(ExperimentResult):
    rows: list[Row]
    farm_years: list[dict]  # P1: farm, year scored, method, kind, budget, param, count, unit_years, n_det, n_eps
    seconds: float


def _grid(c, sc, b, make, lo, hi, n):
    """Per grid value: exempt-false and opening counts per (unit, month), detection per labelled stop."""
    nu, nm = len(b.ctx.units), len(b.ctx.months)
    xs = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    fex, fop, det = np.zeros((n, nu, nm)), np.zeros((n, nu, nm)), []
    for g, x in enumerate(xs):
        out = make(float(x))
        fl = sc.ticket_flags(c, b, out[1])
        u, m = fl["u"].to_numpy(int), fl["m"].to_numpy(int)
        np.add.at(fop[g], (u, m), 1.0)
        np.add.at(fex[g], (u, m), fl["false_ex"].to_numpy(float))
        es = _sb._metrics(c, sc, b, out, None)[2]
        det.append(np.asarray(es["det"], dtype=float))
    return xs, fex, fop, np.array(det), np.asarray(es["u"], int), np.asarray(es["m"], int)


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    F = []  # per farm: dict
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        methods = {m.name: m for m in c.methods()}
        make = {
            "ours_1d": lambda x: rc.out_of(c, b, sim.episodes(x, 1)),
            "ours_3d": lambda x: rc.out_of(c, b, sim.episodes(x, 3)),
            "rule_xy": lambda x: methods["rule_xy"].knob(b, c.PRIMARY_EPS, x),
            "leloux_pub": lambda x: methods["leloux_pub"].knob(b, c.PRIMARY_EPS, x),
        }
        cy = np.asarray(sc.cell_years(b), dtype=float)
        yr = np.array([int(m[:4]) for m in b.ctx.months])
        f = {"name": name, "cy": cy, "yr": yr, "arms": {}}
        for nm_, mk in make.items():
            xs, fex, fop, det, eu, em = _grid(c, sc, b, mk, *BR[nm_], config.grid_points)
            f["arms"][nm_] = {"xs": xs, "false": fex, "open": fop, "det": det}
            f["eu"], f["em"] = eu, em
        F.append(f)

    # one set of two-way draws over all farms (strata = farm), as review_summarise
    u_str = np.concatenate([[i] * f["cy"].shape[0] for i, f in enumerate(F)])
    m_str = np.concatenate([[i] * f["cy"].shape[1] for i, f in enumerate(F)])
    UC = stratified_counts(u_str, config.n_boot, seed=0).astype(float)
    MC = stratified_counts(m_str, config.n_boot, seed=1).astype(float)
    uo = np.cumsum([0] + [f["cy"].shape[0] for f in F])
    mo = np.cumsum([0] + [f["cy"].shape[1] for f in F])
    ones_u, ones_m = np.ones((1, uo[-1])), np.ones((1, mo[-1]))

    rows, fy = [], []

    def closest(counts, target):  # counts (..., G), target (...,): first (most sensitive) grid value on ties
        return np.argmin(np.abs(counts - target[..., None]), axis=-1)

    # ---- P2: tuning inside each draw (and the conditional version with the full-data choice) ----
    for kind, budgets in (("false", config.budgets_false), ("open", config.budgets_open)):
        for B in budgets:
            res = {}
            for mode in ("retuned", "fixed", "point"):
                Wu, Wm = (ones_u, ones_m) if mode == "point" else (UC, MC)
                num = {a: 0.0 for a in BR}
                den = 0.0
                for i, f in enumerate(F):
                    wu, wm = Wu[:, uo[i] : uo[i + 1]], Wm[:, mo[i] : mo[i + 1]]
                    target = B * np.einsum("um,bu,bm->b", f["cy"], wu, wm)
                    we = wu[:, f["eu"]] * wm[:, f["em"]]
                    den = den + we.sum(1)
                    for a, arm in f["arms"].items():
                        cnt = np.einsum("gum,bu,bm->bg", arm[kind], wu, wm, optimize=True)
                        if mode == "fixed":
                            g0 = closest(np.einsum("gum->g", arm[kind])[None], np.array([B * f["cy"].sum()]))[0]
                            gi = np.full(len(target), g0)
                        else:
                            gi = closest(cnt, target)
                        hit = we @ arm["det"].T  # (draws, G)
                        num[a] = num[a] + hit[np.arange(len(gi)), gi]
                res[mode] = {a: num[a] / den for a in num}
            for a in BR:
                rows.append(Row(analysis="P2", kind=kind, budget=B, item=a, value=float(res["point"][a][0])))
            for p, q in PAIRS:
                pt = float(res["point"][p][0] - res["point"][q][0])
                for mode, tag in (("retuned", "P2"), ("fixed", "P2_fixed")):
                    lo, hi = percentile_interval(res[mode][p] - res[mode][q])
                    rows.append(Row(analysis=tag, kind=kind, budget=B, item=f"{p}-{q}", value=pt, lo=lo, hi=hi))

    # ---- P1: parameter set on year y, scored on y + 1 ----
    for kind, budgets in (("false", config.forward_false), ("open", config.forward_open)):
        for B in budgets:
            for mode in ("point", "boot"):
                Wu, Wm = (ones_u, ones_m) if mode == "point" else (UC, MC)
                num = {a: 0.0 for a in BR}
                den, cnt_tot, uy_tot = 0.0, {a: 0.0 for a in BR}, 0.0
                for i, f in enumerate(F):
                    wu, wm = Wu[:, uo[i] : uo[i + 1]], Wm[:, mo[i] : mo[i + 1]]
                    nu = f["cy"].shape[0]
                    uy_year = {int(y): f["cy"][:, f["yr"] == y].sum() for y in np.unique(f["yr"])}
                    kept = sorted(y for y, v in uy_year.items() if v >= config.min_year_fraction * nu)
                    for y in kept:
                        if y + 1 not in kept:
                            continue
                        my, ms = f["yr"] == y, f["yr"] == y + 1
                        es = ms[f["em"]]
                        we = wu[:, f["eu"]] * wm[:, f["em"]] * es[None]
                        den = den + we.sum(1)
                        if mode == "point":
                            uy_tot += uy_year[y + 1]
                        for a, arm in f["arms"].items():
                            g = int(closest(arm[kind][:, :, my].sum((1, 2))[None], np.array([B * uy_year[y]]))[0])
                            hit = we @ arm["det"][g]
                            num[a] = num[a] + hit
                            if mode == "point":
                                n_sc = float(arm[kind][g][:, ms].sum())
                                cnt_tot[a] += n_sc
                                fy.append({"farm": f["name"], "year": y + 1, "method": a, "kind": kind, "budget": B,
                                           "param": float(arm["xs"][g]), "count": n_sc, "unit_years": float(uy_year[y + 1]),
                                           "n_det": float(arm["det"][g][es].sum()), "n_eps": int(es.sum())})  # fmt: skip
                rec = {a: num[a] / den for a in num}
                if mode == "point":
                    point = {a: float(rec[a][0]) for a in rec}
                    for a in BR:
                        rows.append(
                            Row(analysis="P1", kind=kind, budget=B, item=a, value=point[a], rate=cnt_tot[a] / uy_tot)
                        )
                else:
                    for p, q in PAIRS:
                        lo, hi = percentile_interval(rec[p] - rec[q])
                        rows.append(
                            Row(
                                analysis="P1",
                                kind=kind,
                                budget=B,
                                item=f"{p}-{q}",
                                value=point[p] - point[q],
                                lo=lo,
                                hi=hi,
                            )
                        )
    return Result(rows=rows, farm_years=fy, seconds=time.time() - t0)
