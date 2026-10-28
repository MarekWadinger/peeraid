# type: ignore
# ruff: noqa: E501
"""Round-4 L2: cause classes of the FINAL method's (option A) exempt false outage openings on the three development farms.

Reuses ``hot_false_outages`` (classes, SCADA / status-log fields, cuts) unchanged except for the alarm run being explained:
the outage type on the rolling 90-day baseline (``outage_baseline="rolling"``) and x = d - b from the rolling baseline (``freeze=False``),
as in option A. Adds the share of false openings that re-open within 7 days of the unit's previous close (alongside the
class table). POST HOC, EXPLORATORY; no method change.
"""

import time

import pandas as pd

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.simple_rule import _prepare, _simulate


def _load(name):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


h = _load("hot_false_outages")
tc = h.tc


def _xb_rolling(b):
    r, n_hist = _prepare(b.ctx.hist, b.ctx.mon, 0.5, 0.05, "string", "Values")
    _, _, x, base = _simulate(r.to_numpy(dtype=float), n_hist, 90, 0.5, 0.05, 7, freeze=False)
    return r, pd.DataFrame(x, index=r.index, columns=r.columns), pd.DataFrame(base, index=r.index, columns=r.columns)


def _false_openings_optA(c, sc, b):
    units = b.ctx.units
    ep = unit_alarm_episodes(
        b.ctx.hist, b.ctx.mon, groups="string", outage_baseline="rolling", persistent_baseline="frozen"
    )
    ep = ep[ep["unit"].isin(units) & (ep["type"] == "outage")]
    _, tk = c._alarm_out(c._units(b, tc.alarm_frame(ep, b.ctx.mon.index, units)))
    fl = sc.ticket_flags(c, b, tk)
    mon = tk[tk["unit"].isin(units)]
    mon = mon[(mon["open"] >= b.fold.hist_end) & (mon["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
    mon = pd.concat([mon, fl[["false", "false_ex"]]], axis=1)
    mon["day"] = pd.to_datetime(mon["open"]).dt.normalize()
    return mon, len(mon)


h._xb = _xb_rolling
h._false_openings = _false_openings_optA

Config = h.Config
Result = h.Result


def run(config):
    t0 = time.time()
    sc = h._sb._core()
    c = sc.bench_core()
    return Result(fleets=[h._fleet(n, c, sc, config) for n in config.fleets], seconds=time.time() - t0)
