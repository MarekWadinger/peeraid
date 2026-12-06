# type: ignore
# ruff: noqa: E501, B023
"""Energy value of the recall lead (``energy_value_prestatement.md``). Re-matches ours_1d, the duration rule, the peer rule
(code path of ``review26_r1``) and the prediction rule (daily-energy port, ``review28``) to the same budgets and stores, per
stop and method, the unit's daily shortfall ``-x * m_G`` summed over the whole stop and after the first opening.
EXPLORATORY (seen farms; the withheld Hill of Towie 2025 year is not loaded)."""

import time

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection import competitors as cp
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import _peer_groups


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
tc, _sb, _w6 = rc.tc, rc._sb, rc._w6
BR = {"ours_1d": (0.06, 1.5), "rule_xy": (0.03, 1.0), "leloux_pub": (0.3, 8.0), "papatheou_port": (0.3, 8.0)}
GRACE_DAYS = 2


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    budgets_false: list[float] = [2.2]
    budgets_open: list[float] = [2.0]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MethodRow(_S):
    method: str
    mode: str
    knob: float
    target: float
    realised: float
    ok: bool
    recall: float
    n_detected: float
    ttd: list[int]  # days from onset to first opening, -1 = missed
    shortfall_after: list[float]  # kWh unaddressed per stop


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    stop_unit: list[int]
    stop_month: list[int]
    stop_onset: list[str]
    stop_end: list[str]
    shortfall_full: list[float]  # kWh over [onset, end]
    n_nan_days: list[int]  # stop days without a valid x
    stop_days: list[int]
    median_peer_kwh: float
    rows: list[MethodRow]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def shortfall_matrix(b, sim) -> pd.DataFrame:
    """Daily shortfall (1 + b_roll) m_G - E = -x m_G, days x units (kWh), NaN where x is undefined."""
    full = pd.concat([b.ctx.hist, b.ctx.mon])
    y = full.xs("Values", level=0, axis=1).astype(float)
    peer = y.T.groupby(_peer_groups(y.columns, "string")).transform("median").T
    x = pd.DataFrame(sim.x, index=sim.index, columns=sim.cols)
    return -x * peer.where(peer > 0).reindex(index=sim.index, columns=sim.cols)


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        uy = float(b.ctx.unit_years)
        methods = {m.name: m for m in c.methods()}
        make = {
            "ours_1d": lambda x: rc.out_of(c, b, sim.episodes(x, 1)),
            "rule_xy": lambda x: methods["rule_xy"].knob(b, c.PRIMARY_EPS, x),
            "leloux_pub": lambda x: methods["leloux_pub"].knob(b, c.PRIMARY_EPS, x),
            "papatheou_port": lambda x: c._alarm_out(
                c._units(b, cp.papatheou_evs(b.ctx.hist, b.ctx.mon, alpha=10.0 ** (-x), groups="fleet").astype(bool))
            ),
        }
        S = shortfall_matrix(b, sim)
        sc_ep = b.ctx.scored.reset_index(drop=True)
        full, nan_days, ndays = [], [], []
        for u, on, en in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
            s = S.loc[(S.index >= on) & (S.index <= en), u]
            full.append(float(s.sum()))
            nan_days.append(int(s.isna().sum()))
            ndays.append(int(len(s)))
        rows = []
        for kind, budgets in (("open", config.budgets_open), ("false", config.budgets_false)):
            for B in budgets:
                target = int(round(B * uy))
                for nm, mk in make.items():
                    outs, counts = {}, {}

                    def count(x, mk=mk, outs=outs, counts=counts, kind=kind):
                        if x not in outs:
                            outs[x] = mk(x)
                            counts[x] = rc.false_count(c, sc, b, outs[x]) if kind == "false" else int(len(outs[x][1]))
                        return counts[x]

                    x, n = tc.match_count(count, target, BR[nm])
                    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
                    met, _, es = _sb._metrics(c, sc, b, outs[x], None)
                    ttd = [int(v) for v in es["ttd"]]
                    after = []
                    for k, (u, on, en) in enumerate(sc_ep[["unit", "onset", "end"]].itertuples(index=False)):
                        lo = on if ttd[k] < 0 else on + pd.Timedelta(days=ttd[k] + 1)
                        s = S.loc[(S.index >= lo) & (S.index <= en), u]
                        after.append(float(s.sum()))
                    rows.append(MethodRow(method=nm, mode=f"{kind}{B}", knob=float(x), target=float(target),
                                          realised=float(n), ok=ok, recall=met["recall"], n_detected=met["n_detected"],
                                          ttd=ttd, shortfall_after=after))  # fmt: skip
        uidx = {u: i for i, u in enumerate(b.ctx.units)}
        months = {m: i for i, m in enumerate(b.ctx.months)}
        fleets.append(Fleet(
            fleet=name, n_units=len(b.ctx.units), unit_years=uy, months=list(b.ctx.months), units=list(b.ctx.units),
            cell_years=sc.cell_years(b), stop_unit=[uidx[u] for u in sc_ep["unit"]],
            stop_month=[months[m] for m in pd.PeriodIndex(sc_ep["onset"], freq="M").astype(str)],
            stop_onset=[str(t.date()) for t in sc_ep["onset"]], stop_end=[str(t.date()) for t in sc_ep["end"]],
            shortfall_full=full, n_nan_days=nan_days, stop_days=ndays,
            median_peer_kwh=float(np.nanmedian(pd.concat([b.ctx.hist, b.ctx.mon]).xs("Values", level=0, axis=1).to_numpy())),
            rows=rows))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
