# type: ignore
# ruff: noqa: E501, B023
"""R2 of ``review26_prestatement.md``: the outage alarm whose rolling baseline skips the days on which the unit's outage alarm is
open ("fix"), against the stated rolling baseline. A method change after the withheld test, evaluated on development data only.
Built from the library ``simple_rule._simulate`` (``freeze=True``, persistent rule switched off by a huge d_small). EXPLORATORY."""

import time
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import RULE_OUTAGE, _simulate


def _core():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("review_core.py")
    spec = importlib.util.spec_from_file_location("experiments.review_core", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _core()
tc, _sb, _w6, Row = rc.tc, rc._sb, rc._w6, rc.Row
D_OFF = 1e9  # persistent rule off


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    long_days: int = 30
    after_days: int = 45
    # None: the plan's target, the duration rule's published count. A number: that many exempt false alarms per
    # turbine-year, target round(B x turbine-years) per farm as in R1.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    rows: list[Row]
    checks: dict[str, bool]
    long_stops: list[dict[str, Any]]
    after_long: list[dict[str, Any]]
    risk: list[dict[str, Any]]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def episodes_of(sim, thr: float, freeze: bool) -> pd.DataFrame:
    alarm, opened, _, _ = _simulate(sim.d, sim.n_hist, 90, thr, D_OFF, 7, freeze=freeze)
    rows = []
    for t, j in zip(*np.nonzero(opened == RULE_OUTAGE), strict=True):
        off = np.flatnonzero(~alarm[t + 1 :, j])
        rows.append((sim.cols[j], sim.index[t], sim.index[t + 1 + off[0]] if len(off) else pd.NaT, "outage"))
    df = pd.DataFrame(rows, columns=["unit", "open", "close", "type"])
    return df.sort_values(["unit", "open"]).reset_index(drop=True)


def tickets_flags(c, sc, b, out) -> pd.DataFrame:
    tk = out[1]
    tk = tk[tk["unit"].isin(b.ctx.units)]
    tk = tk[(tk["open"] >= b.fold.hist_end) & (tk["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
    fl = sc.ticket_flags(c, b, out[1])
    assert len(fl) == len(tk)
    tk = tk.assign(false=fl["false"].to_numpy(), false_ex=fl["false_ex"].to_numpy())
    tk["days"] = (tk["close"] - tk["open"]).dt.days + 1
    tk["open_at_end"] = tk["close"] == b.ctx.mon.index[-1]
    return tk


def risk_row(tk: pd.DataFrame, variant: str, mode: str, fleet: str) -> dict:
    out: dict[str, Any] = {"fleet": fleet, "variant": variant, "mode": mode, "n_tickets": int(len(tk))}
    for key in ("false", "false_ex"):
        f = tk[tk[key]]
        out[f"{key}_n"] = int(len(f))
        out[f"{key}_longest_days"] = int(f["days"].max()) if len(f) else 0
        out[f"{key}_gt30"] = int((f["days"] > 30).sum())
        out[f"{key}_open_at_end"] = int(f["open_at_end"].sum())
    return out


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        sim = rc.Sim(b)
        units = b.ctx.units
        checks = {}
        for d in (0.5, 0.8):
            ref = sim.episodes(d).sort_values(["unit", "open"]).reset_index(drop=True)
            mine = episodes_of(sim, d, freeze=False)
            far = pd.Timestamp("2100-01-01")
            checks[f"nofreeze_equals_stated_d{d}"] = bool(
                len(ref) == len(mine) and (ref["unit"] == mine["unit"]).all() and (ref["open"] == mine["open"]).all()
                and (ref["close"].fillna(far) == mine["close"].fillna(far)).all()
            )  # fmt: skip
        methods = {m.name: m for m in c.methods()}
        mk = {
            "stated": lambda x: rc.out_of(c, b, sim.episodes(x)),
            "fix": lambda x: rc.out_of(c, b, episodes_of(sim, x, True)),
        }
        rows: list = []
        out_rx = methods["rule_xy"].nominal(b, c.PRIMARY_EPS)
        met = rc.add(rows, c, sc, b, "rule_xy", "published", out_rx, under=False)
        if config.budget_false is None:
            target, mode_m = int(met["n_false_exempt"]), "matched:rule_xy"
        else:
            target, mode_m = (
                int(round(config.budget_false * float(b.ctx.unit_years))),
                f"matched:{config.budget_false:g}",
            )
        outs = {}
        for v in ("stated", "fix"):
            outs[(v, "cut0.5")] = mk[v](0.5)
            rc.add(rows, c, sc, b, v, "cut0.5", outs[(v, "cut0.5")], knob=0.5, under=False)
            x, n, ok, o = rc.match(c, sc, b, mk[v], target, rc.BRACKET)
            outs[(v, mode_m)] = o
            rc.add(rows, c, sc, b, v, mode_m, o, knob=float(x), ok=ok, under=False,
                   params={"cut": float(x), "target_false_exempt": float(target), "realised_false_exempt": float(n)})  # fmt: skip
        sc_ep = b.ctx.scored
        ey = b.ctx.ey
        long_stops, after_long, risk = [], [], []
        for (v, mode), out in outs.items():
            tk = tickets_flags(c, sc, b, out)
            risk.append(risk_row(tk, v, mode, name))
            a = out[0].reindex(columns=units).fillna(False).astype(bool)
            r = next(r for r in rows if r.method == v and r.mode == mode)
            det = r.episodes["det"]
            for i, (u, o, e) in enumerate(sc_ep[["unit", "onset", "end"]].itertuples(index=False)):
                dur = int((e - o).days) + 1
                if dur >= config.long_days:
                    mine = tk[(tk["unit"] == u) & (tk["close"] >= o) & (tk["open"] <= e)]
                    long_stops.append({"fleet": name, "variant": v, "mode": mode, "unit": str(u), "onset": str(o.date()),
                                       "end": str(e.date()), "stop_days": dur, "alarmed": bool(det[i]),
                                       "open_days": int(a.loc[o:e, u].sum()) if u in a.columns else 0,
                                       "closed_while_down": bool(((mine["close"] >= o) & (mine["close"] + pd.Timedelta(days=1) < e)).any()),
                                       "alarm_runs": [f"{a_.date()}..{z_.date()}" for a_, z_ in zip(mine["open"], mine["close"], strict=True)],
                                       "alarm_run_days": [int(v_) for v_ in mine["days"]]})  # fmt: skip
                prev = ey[
                    (ey["unit"] == u) & (ey["end"] < o) & ((ey["end"] - ey["onset"]).dt.days + 1 >= config.long_days)
                ]
                if len(prev):
                    gap = int((o - prev["end"].max()).days)
                    if 1 <= gap <= config.after_days:
                        after_long.append({"fleet": name, "variant": v, "mode": mode, "unit": str(u), "onset": str(o.date()),
                                           "gap_days": gap, "detected": bool(det[i])})  # fmt: skip
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep),
                            months=list(b.ctx.months), units=list(units), cell_years=sc.cell_years(b), rows=rows,
                            checks=checks, long_stops=long_stops, after_long=after_long, risk=risk))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
