# type: ignore
# ruff: noqa: E501, B023, E731
"""A1, A2 and the wind part of A4 of ``review3_prestatement.md`` (Hill of Towie, Penmanshiel, Kelmarsh, development years).

A1/A2: fault-stop duration floor 24 h (reference, the published labels), 48 h, 72 h. Hill of Towie: ``hill_of_towie_fault_labels(min_hours=...)``;
Penmanshiel / Kelmarsh: ``cubico_fault_labels(min_hours=...)``. Fault stops shorter than the floor (but at least the 24 h of the published labels)
become EXEMPT: Hill of Towie adds their unit-days (+- GRACE) to the exempt mask; for the Cubico farms the exempt rule (every Stop run >= 24 h of any
IEC category) already covers them. Harness, strict credit, exempt convention and log-bisection matching as ``decoupling_wind`` (E5) and
``review_core``: ours 1 d and ours 3 d (outage alarm, rolling baseline) matched to the duration rule's (``rule_xy``) exempt false count.
Per stop: whole-stop lost energy (``fold.lost`` over [onset, end], as E5), lost energy from the day after the notification (onset + ttd) to the
stop's end (A2), remaining stop days at notification, and the number of deficit days n_def (days of [onset, end] valid and enabled with
x_roll < -c3, c3 = the matched cut of the 3-day variant on that farm and floor; ``round5`` M1 definition).
A4 (wind): published cuts, option A (outage rolling, lasting loss frozen), on the 24 h fold only.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.datasets import EXTERNAL_DIR, HOT_HELDOUT, cubico_fault_labels, hill_of_towie_fault_labels
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _sib("review_core")
r3c = _sib("review3_core")
tc, _sb, _w6, Row = rc.tc, rc._sb, rc._w6, rc.Row
FLOORS = (24, 48, 72)


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    floors: list[int] = [24, 48, 72]
    # None: the duration rule at its published setting (the plan). A number: the duration rule tuned to that many exempt
    # false alarms per turbine-year (``review_core.rule_xy_out``), so every count matched to it sits at that budget.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    floor: int
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    dur_days: list[int]
    lost_whole: list[float]
    lost_after: dict[str, list[float]]
    remaining_days: dict[str, list[float | None]]
    n_def: list[int]
    c3: float | None
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    a4: list[dict]
    seconds: float


def hot_fold(c, floor: int, cache: dict):
    """Hill of Towie 2016-2024 as ONE fleet (``v6_wind.hot_fold``) with the fault floor ``floor`` h; shorter stops (>= 24 h) become exempt."""
    jr, jam = c._jreal, c._jam
    rl = hill_of_towie_fault_labels(min_hours=float(floor))
    X = rl.X
    cols = X["Values"].columns
    if "ex" not in cache:
        ex = None
        for years, root in (
            ([2016, 2017, 2018, 2019], EXTERNAL_DIR / HOT_HELDOUT),
            ([2020, 2021, 2022, 2023, 2024], EXTERNAL_DIR),
        ):
            part = jr.hot_exempt(years, root, X.index, cols)
            ex = part if ex is None else (ex | part)
        cache["ex"] = ex
        cache["ep24"] = rl.episodes if floor == 24 else hill_of_towie_fault_labels(min_hours=24.0).episodes
    ex = cache["ex"].copy()
    if floor != 24:
        keep = set(zip(rl.episodes["unit"], rl.episodes["onset"], rl.episodes["end"], strict=True))
        g = pd.Timedelta(days=jam.GRACE)
        for u, o, e in cache["ep24"][["unit", "onset", "end"]].itertuples(index=False):
            if (u, o, e) not in keep and u in ex.columns:
                ex.loc[o - g : e + g, u] = True
    hist_end = X.index[0] + pd.DateOffset(years=1)
    return jam._slice("hot", f"floor{floor}", X, rl.episodes, rl.lost_energy, hist_end, X.index[-1], "string", ex, "v6")


def cubico_fold(c, farm: str, floor: int):
    """``jam_core.heldout_fold`` with ``cubico_fault_labels(min_hours=floor)``; the exempt rule is unchanged (it covers every Stop run >= 24 h)."""
    jam = c._jam
    rl = cubico_fault_labels(farm, min_hours=float(floor), root=jam.DATA)
    X = rl.X
    start = pd.Timestamp("2016-05-01") if farm == "kelmarsh" else X.index[0]
    last = pd.Timestamp("2023-12-31") if farm == "penmanshiel" else X.index[-1]
    X = X.loc[X.index >= start]
    ep = rl.episodes[rl.episodes["onset"] >= start]
    hist_end = start + pd.DateOffset(years=1)
    ex = jam.cubico_exempt(farm, X.index, X["Values"].columns)
    return jam._slice(farm, f"floor{floor}", X, ep, rl.lost_energy, hist_end, last, "string", ex, "heldout")


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets, a4 = [], []
    for name in config.fleets:
        cache: dict = {}
        for floor in config.floors:
            fold = hot_fold(c, floor, cache) if name == "hot" else cubico_fold(c, name, floor)
            b = c.Bench(name, fold=fold)
            units = b.ctx.units
            sim = rc.Sim(b)
            rows: list = []
            ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
            t_rxy = int(
                rc.add(
                    rows, c, sc, b, "rule_xy", "published", rc.rule_xy_out(c, sc, b, config.budget_false), under=False
                )["n_false_exempt"]
            )
            knobs = {}
            for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
                x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET)
                knobs[nm] = float(x)
                rc.add(rows, c, sc, b, nm, "matched:rule_xy", out, knob=float(x), ok=ok, under=False,
                       params={"cut": float(x), "target_false_exempt": float(t_rxy), "realised_false_exempt": float(n)})  # fmt: skip
            sc_ep = b.ctx.scored
            lost = b.fold.lost
            lost_whole, dur = [], []
            for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
                lost_whole.append(float(lost.loc[o:e, u].sum()) if u in lost.columns else 0.0)
                dur.append(int((e - o).days) + 1)
            lost_after, remaining = {}, {}
            for nm in ("rule_xy", "ours_1d", "ours_3d"):
                r = next(r for r in rows if r.method == nm)
                ttd = r.episodes["ttd"]
                la, rem = [], []
                for (u, o, e), t in zip(sc_ep[["unit", "onset", "end"]].itertuples(index=False), ttd, strict=True):
                    if t < 0:
                        la.append(0.0)
                        rem.append(None)
                        continue
                    notif = o + pd.Timedelta(days=int(t))
                    la.append(
                        float(lost.loc[notif + pd.Timedelta(days=1) : e, u].sum())
                        if (u in lost.columns and notif < e)
                        else 0.0
                    )
                    rem.append(float(max((e - notif).days, 0)))
                lost_after[nm], remaining[nm] = la, rem
            c3 = knobs["ours_3d"]
            n_def = []
            idx = sim.index
            for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
                j = sim.cols.index(u)
                m = (idx >= o) & (idx <= e)
                xs = sim.x[m, j]
                n_def.append(int(((~np.isnan(xs)) & sim.en[m, j] & (xs < -c3)).sum()))
            fleets.append(Fleet(fleet=name, floor=floor, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep),
                                months=list(b.ctx.months), units=list(units), cell_years=sc.cell_years(b), dur_days=dur,
                                lost_whole=lost_whole, lost_after=lost_after, remaining_days=remaining, n_def=n_def, c3=c3, rows=rows))  # fmt: skip
            if floor == 24:  # A4 on the published labels
                ep = unit_alarm_episodes(
                    b.ctx.hist, b.ctx.mon, groups="string", outage_baseline="rolling", persistent_baseline="frozen"
                )
                ep = ep[ep["unit"].isin(units)]
                mon_idx = b.ctx.mon.index
                fr = {t: tc.alarm_frame(ep[ep["type"] == t], mon_idx, units) for t in ("outage", "persistent")}
                either = fr["outage"] | fr["persistent"]
                under_out = under_any = 0
                for u, o in zip(sc_ep["unit"], sc_ep["onset"], strict=True):
                    prev = o - pd.Timedelta(days=1)
                    if prev in mon_idx and u in either.columns:
                        under_out += int(fr["outage"].loc[prev, u])
                        under_any += int(either.loc[prev, u])
                for t in ("outage", "persistent"):
                    a4.append({"site": name, "kind": "wind", "type": t, **r3c.standing(ep[ep["type"] == t], mon_idx, units),
                               "n_faults": len(sc_ep), "n_faults_start_under_outage_alarm": under_out if t == "outage" else None,
                               "n_faults_start_under_either": under_any if t == "outage" else None})  # fmt: skip
    return Result(fleets=fleets, a4=a4, seconds=time.time() - t0)
