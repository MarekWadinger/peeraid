# type: ignore
# ruff: noqa: E501, B023, E731
"""Forward calibration of the outage cut's budget (``budget_forward_prestatement.md``).

Per farm (A1 folds, 24 h labels, strict credit, exempt convention as ``review3_wind``), the one-day outage alarm (``review_core.Sim``) is run on a
log grid of cuts; per calendar year the openings, exempt false openings, detected and scored stops and observed turbine-years are stored. The
rolling-origin choice of the cut (closest count in the calibration window, ties to the smaller cut) and the scoring in the next year are table
arithmetic on that grid. The withheld Hill of Towie 2025 year is not loaded."""

import importlib.util
import time
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

BAND = (0.8, 1.25)


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _sib("review_core")
w3 = _sib("review3_wind")


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    grid_points: int = 201
    cut_lo: float = 0.06
    cut_hi: float = 1.5
    fixed_cut: float = 0.5
    min_year_fraction: float = 0.5
    targets_open: list[float] = [2.0, 4.0]
    targets_false_exempt: list[float] = [3.3, 1.0]


class Result(ExperimentResult):
    grid: list[dict]  # farm, cut, year, n_open, n_false_ex, n_det, n_eps
    years: list[dict]  # farm, year, unit_years, n_units, kept
    farm_years: list[dict]  # per farm, variant, target, calibration year, test year
    fixed: list[dict]  # per farm, year, target: fixed-cut ratio
    seconds: float


def per_year(c, sc, b, cut, sim, year_list):
    ep = sim.episodes(cut, 1)
    out = rc.out_of(c, b, ep)
    tickets = out[1]
    fl = sc.ticket_flags(c, b, tickets)
    tk = tickets[tickets["unit"].isin(b.ctx.units)]
    tk = tk[(tk["open"] >= b.fold.hist_end) & (tk["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
    assert len(tk) == len(fl)
    yr = tk["open"].dt.year.to_numpy()
    s = c._jam.score_tickets(tickets, b.fold, b.ctx)
    det = np.asarray(s["ttd"]) >= 0
    eyr = b.ctx.scored["onset"].dt.year.to_numpy()
    rows = []
    for y in year_list:
        m = yr == y
        e = eyr == y
        rows.append({"year": int(y), "n_open": int(m.sum()), "n_false_ex": int(fl["false_ex"].to_numpy()[m].sum()),
                     "n_det": int(det[e].sum()), "n_eps": int(e.sum())})  # fmt: skip
    return rows


def closest(cuts, counts, target):
    """Index of the grid cut whose count is closest to ``target``; ties to the smaller cut (cuts ascend)."""
    d = np.abs(np.asarray(counts, dtype=float) - target)
    return int(np.flatnonzero(d == d.min())[0])


def run(config: Config) -> Result:
    t0 = time.time()
    sc = rc._sb._core()
    c = sc.bench_core()
    cuts = np.exp(np.linspace(np.log(config.cut_lo), np.log(config.cut_hi), config.grid_points))
    all_cuts = sorted({*map(float, cuts), float(config.fixed_cut)})
    grid, years, fy, fixed = [], [], [], []
    for name in config.fleets:
        fold = w3.hot_fold(c, 24, {}) if name == "hot" else w3.cubico_fold(c, name, 24)
        b = c.Bench(name, fold=fold)
        sim = rc.Sim(b)
        obs = b.ctx.obs
        uy_y = obs.groupby(obs.index.year).sum().sum(axis=1) / 365.25
        n_units = len(b.ctx.units)
        ylist = sorted(int(y) for y in uy_y.index)
        kept = [y for y in ylist if uy_y[y] / n_units >= config.min_year_fraction]
        for y in ylist:
            years.append({"farm": name, "year": y, "unit_years": float(uy_y[y]), "n_units": n_units, "kept": y in kept})
        tab = {}  # cut -> {year: row}
        for cut in all_cuts:
            rows = per_year(c, sc, b, cut, sim, ylist)
            tab[cut] = {r["year"]: r for r in rows}
            grid += [{"farm": name, "cut": cut} | r for r in rows]
        gcuts = [float(x) for x in cuts]
        uy = {y: float(uy_y[y]) for y in kept}
        targets = [("open", t) for t in config.targets_open] + [("false_ex", t) for t in config.targets_false_exempt]
        key = {"open": "n_open", "false_ex": "n_false_ex"}
        for kind, rate in targets:
            for y in kept:
                for cut in (config.fixed_cut,):
                    r = tab[cut][y]
                    fixed.append({"farm": name, "year": y, "kind": kind, "rate": rate, "cut": cut,
                                  "count": r[key[kind]], "target_count": rate * uy[y], "ratio": r[key[kind]] / (rate * uy[y]),
                                  "recall": r["n_det"] / r["n_eps"] if r["n_eps"] else None, "n_eps": r["n_eps"], "n_det": r["n_det"]})  # fmt: skip
            for variant in ("single", "expanding"):
                for y in kept:
                    if y + 1 not in kept:
                        continue
                    cal = [y] if variant == "single" else [k for k in kept if k <= y]
                    cnt = [sum(tab[g][k][key[kind]] for k in cal) for g in gcuts]
                    tgt_cal = rate * sum(uy[k] for k in cal)
                    i = closest(gcuts, cnt, tgt_cal)
                    th = gcuts[i]
                    r = tab[th][y + 1]
                    tgt_next = rate * uy[y + 1]
                    fy.append({"farm": name, "variant": variant, "kind": kind, "rate": rate, "cal_year": y, "test_year": y + 1,
                               "cal_years": cal, "cut": th, "cal_count": cnt[i], "cal_target": tgt_cal,
                               "test_count": r[key[kind]], "test_target": tgt_next, "ratio": r[key[kind]] / tgt_next,
                               "recall": r["n_det"] / r["n_eps"] if r["n_eps"] else None, "n_eps": r["n_eps"], "n_det": r["n_det"],
                               "poisson_in_band": float(poisson.cdf(np.floor(BAND[1] * tgt_next + 1e-9), tgt_next)
                                                        - poisson.cdf(np.ceil(BAND[0] * tgt_next - 1e-9) - 1, tgt_next))})  # fmt: skip
    return Result(grid=grid, years=years, farm_years=fy, fixed=fixed, seconds=time.time() - t0)
