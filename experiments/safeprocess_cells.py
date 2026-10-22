# type: ignore
"""Unit x calendar-month cells of the published competitors' false openings and alarm days (SAFEPROCESS evidence).

Rescoring support, no tuning: the stored ``bench_<fleet>`` rows keep false openings per unit and per month but not per
(unit, month) cell, which a two-way block bootstrap needs. This run rebuilds the same fold (``bench_core.Bench``), runs
the published operating points of the competitors with a design rate (and the Papatheou block-30 variant of
``bench_fixfold``) and records, per cell, openings, false openings (event level, raw and exempt, via
``jam_core.score_tickets`` on the cell's tickets), the alarm days on normal unit-days and the normal and observed
unit-days (``episodes.alarm_metrics`` definitions). ``safeprocess_summary.py`` checks that the cell sums reproduce the
stored ``n_false_exempt`` and ``far_day`` of the bench rows before using them.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection import competitors as _cp
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

METHODS = ("papatheou_evs", "ali_peer_index", "leloux_pub", "cosmo_pub", "cambron_ewma", "skomedal_pub", "rule_xy")
VARIANTS = ("papatheou_evs_block30",)
GRACE = 2


def _core():
    path = Path(__file__).with_name("bench_core.py")
    spec = importlib.util.spec_from_file_location("experiments.bench_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleet: str
    methods: list[str] = list(METHODS) + list(VARIANTS)


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MethodCells(_S):
    method: str
    tickets: list[list[int]]
    """[unit index, month index, openings, false openings, false openings not in an exempt window]."""
    alarm_days: list[list[int]]
    """[unit index, month index, alarmed normal unit-days]."""
    n_open: int
    n_false_exempt: int
    far_day: float


class Result(ExperimentResult):
    fleet: str
    units: list[str]
    months: list[str]
    exposure: list[list[float]]
    """[unit index, month index, observed unit-days, normal unit-days] for every cell with an observed day."""
    unit_years: float
    methods: list[MethodCells]


def _normal_mask(c: Any, b: Any, alarms: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(normal, observed) day x unit masks on the monitored rows, as ``episodes.alarm_metrics`` builds them."""
    sub = alarms[[u for u in b.ctx.units if u in alarms.columns]].astype(bool)
    obs = b.ctx.obs[sub.columns].reindex(sub.index).fillna(False).to_numpy(bool)
    ref = b.fold.hist_end
    keep = np.asarray(sub.index >= ref)
    sub, obs = sub.loc[keep], obs[keep]
    day = ((pd.Series(sub.index).dt.normalize() - ref.normalize()).dt.days).to_numpy(int)
    ey = b.ctx.ey
    ep_day_on = (pd.to_datetime(ey["onset"]).dt.normalize() - ref.normalize()).dt.days.to_numpy(int)
    ep_day_end = (pd.to_datetime(ey["end"]).dt.normalize() - ref.normalize()).dt.days.to_numpy(int)
    excluded = np.zeros(sub.shape, dtype=bool)
    cols = list(sub.columns)
    for u, on, en in zip(ey["unit"], ep_day_on, ep_day_end, strict=True):
        if on < 0 or u not in cols:
            continue
        excluded[:, cols.index(u)] |= (day >= on) & (day <= en + GRACE)
    return obs & ~excluded, obs, sub


def run(config: Config) -> Result:
    c = _core()
    b = c.Bench(config.fleet)
    jam = c._jam
    ms = {m.name: m for m in c.methods()}
    units = list(b.ctx.units)
    months = list(b.ctx.months)
    uidx = {u: i for i, u in enumerate(units)}
    midx = {m: i for i, m in enumerate(months)}
    hist, mon = b.ctx.hist, b.ctx.mon
    outs: dict[str, Any] = {}
    for name in config.methods:
        if name in VARIANTS:
            outs[name] = c._alarm_out(c._units(b, _cp.papatheou_evs(hist, mon, alpha=0.01, block=30, groups="fleet")))
        else:
            assert not ms[name].eps_mapped, name
            outs[name] = ms[name].nominal(b, c.PRIMARY_EPS)
    exposure_done = False
    exposure: list[list[float]] = []
    cells: list[MethodCells] = []
    for name, (alarms, tickets) in outs.items():
        nm, ob, sub = _normal_mask(c, b, alarms)
        if not exposure_done:
            mo = pd.PeriodIndex(sub.index, freq="M").astype(str)
            for j, u in enumerate(sub.columns):
                for mm in pd.unique(mo):
                    sel = np.asarray(mo == mm)
                    o = int(ob[sel, j].sum())
                    if o:
                        exposure.append([uidx[u], midx[mm], float(o), float(nm[sel, j].sum())])
            exposure_done = True
        mo = pd.PeriodIndex(sub.index, freq="M").astype(str)
        ad = []
        a = sub.to_numpy(bool) & nm
        for j, u in enumerate(sub.columns):
            for mm in pd.unique(mo):
                n = int(a[np.asarray(mo == mm), j].sum())
                if n:
                    ad.append([uidx[u], midx[mm], n])
        tk = tickets[tickets["unit"].isin(units)]
        tk = tk[(tk["open"] >= b.fold.hist_end) & (tk["open"] <= b.fold.X.index[-1])]
        tk = tk.assign(_m=pd.PeriodIndex(tk["open"], freq="M").astype(str))
        trows = []
        for (u, mm), g in tk.groupby(["unit", "_m"]):
            s = jam.score_tickets(g.drop(columns="_m"), b.fold, b.ctx)
            trows.append([uidx[u], midx[mm], int(s["n_open"]), int(s["n_false"]), int(s["n_false_exempt"])])
        total = jam.score_full(alarms, tickets, b.fold, b.ctx)
        cells.append(
            MethodCells(
                method=name, tickets=trows, alarm_days=ad, n_open=int(total["n_open"]),
                n_false_exempt=int(total["n_false_exempt"]), far_day=float(total["far_day"]),
            )
        )  # fmt: skip
    return Result(fleet=config.fleet, units=units, months=months, exposure=exposure, unit_years=float(b.ctx.unit_years),
                  methods=cells)  # fmt: skip
