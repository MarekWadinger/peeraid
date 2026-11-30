# type: ignore
# ruff: noqa: E501, E731
"""H8 of ``review14_prestatement.md``: attribution of the exempt false openings of our 1 d and 3 d outage arms, each at its A1 matched cut.

Arms, folds, matching as ``review3_wind`` (A1: rolling baseline, published gate, cuts matched to the duration rule's exempt false count). Each exempt false
opening is classified on its opening day with ``hot_false_outages`` UNCHANGED (``_hot_parts`` / ``_cubico_parts`` for the day's decomposition, ``_classify`` with
the Config defaults: low wind share 0.10, wind ratio 0.85). One input differs by construction: the baseline part of the decomposition is the arm's own rolling baseline
(``cls``); the protected baseline of the original diagnosis is given as ``cls_protected_b`` (sensitivity). Partial-loss share = derating or curtailment + unexplained.
"""

import importlib.util
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import _simulate


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r11 = _sib("review11")
hf = _sib("hot_false_outages")
rc, w3, tc = r11.rc, r11.w3, r11.tc


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    # None: the duration rule at its published setting (the plan). A number: the duration rule tuned to that many exempt
    # false alarms per turbine-year (``review_core.rule_xy_out``), so every count matched to it sits at that budget.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Opening(_S):
    arm: str
    unit: str
    day: str
    cls: str
    cls_protected_b: str
    d: float
    b_rolling: float
    b_protected: float
    e_med_kwh: float


class Fleet(_S):
    fleet: str
    unit_years: float
    n_units: int
    target_false_exempt: int
    cuts: dict[str, float]
    n_false_exempt: dict[str, int]
    n_openings: dict[str, int]
    openings: list[Opening]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def tickets_of(c, sc, b, out) -> pd.DataFrame:
    """The monitored-window ticket table with ``false`` / ``false_ex`` flags and the opening day (as ``hot_false_outages._false_openings``)."""
    tk = out[1]
    units = b.ctx.units
    fl = sc.ticket_flags(c, b, tk)
    mon = tk[tk["unit"].isin(units)]
    mon = mon[(mon["open"] >= b.fold.hist_end) & (mon["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
    mon = pd.concat([mon, fl[["false", "false_ex"]]], axis=1)
    mon["day"] = pd.to_datetime(mon["open"]).dt.normalize()
    return mon


def one(c, sc, name: str, cfg: hf.Config, budget: float | None = None) -> Fleet:
    fold = w3.hot_fold(c, 24, {}) if name == "hot" else w3.cubico_fold(c, name, 24)
    b = c.Bench(name, fold=fold)
    sim = rc.Sim(b)
    ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
    t_rxy = int(c.score(b, rc.rule_xy_out(c, sc, b, budget), c.PRIMARY_EPS, None)[0]["n_false_exempt"])
    cuts, outs = {}, {}
    for arm, k in (("ours_1d", 1), ("ours_3d", 3)):
        x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET)
        assert ok, (name, arm)
        cuts[arm], outs[arm] = float(x), out
    X = b.fold.X["Values"]
    d_all = pd.DataFrame(sim.d, index=sim.index, columns=sim.cols)
    base_roll = pd.DataFrame(
        _simulate(sim.d, sim.n_hist, 90, 0.5, 0.05, 7, freeze=False)[3], index=sim.index, columns=sim.cols
    )
    base_prot = pd.DataFrame(_simulate(sim.d, sim.n_hist, 90, 0.5, 0.05, 7)[3], index=sim.index, columns=sim.cols)
    mons, n_open = [], {}
    for arm, out in outs.items():
        mon = tickets_of(c, sc, b, out)
        n_open[arm] = len(mon)
        fx = mon[mon["false_ex"]].copy()
        fx["arm"] = arm
        mons.append(fx)
    fx = pd.concat(mons, ignore_index=True)
    parts = hf._hot_parts(fx, X) if name == "hot" else hf._cubico_parts(fx, X, name)
    df = pd.concat([fx, parts], axis=1)
    df["d"] = [d_all.loc[d, u] for d, u in zip(df["day"], df["unit"], strict=True)]
    df["b_roll"] = [base_roll.loc[d, u] for d, u in zip(df["day"], df["unit"], strict=True)]
    df["b_prot"] = [base_prot.loc[d, u] for d, u in zip(df["day"], df["unit"], strict=True)]
    rated_day = hf.RATED_KW[name] * 24
    mid = cfg.low_wind_shares[len(cfg.low_wind_shares) // 2]
    cls = hf._classify(df.assign(baseline=df["b_roll"]), rated_day, mid, cfg.wind_ratio_cut)
    cls_p = hf._classify(df.assign(baseline=df["b_prot"]), rated_day, mid, cfg.wind_ratio_cut)
    ops = [
        Opening(arm=r.arm, unit=r.unit, day=str(r.day.date()), cls=cls[i], cls_protected_b=cls_p[i], d=float(r.d), b_rolling=float(r.b_roll),
                b_protected=float(r.b_prot), e_med_kwh=float(r.e_med))
        for i, r in zip(df.index, df.itertuples(), strict=True)
    ]  # fmt: skip
    return Fleet(fleet=name, unit_years=float(b.ctx.unit_years), n_units=len(b.ctx.units), target_false_exempt=t_rxy, cuts=cuts,
                 n_false_exempt={a: int((df["arm"] == a).sum()) for a in outs}, n_openings=n_open, openings=ops)  # fmt: skip


def run(config: Config) -> Result:
    t0 = time.time()
    sc = r11._sb._core()
    c = sc.bench_core()
    cfg = hf.Config()
    return Result(fleets=[one(c, sc, f, cfg, config.budget_false) for f in config.fleets], seconds=time.time() - t0)
