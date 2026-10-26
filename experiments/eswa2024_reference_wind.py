# type: ignore
"""ESWA 2024 reference row on the wind fleets: frozen option A outage alarm at the row's false-alarm count.

Harness = ``types_wind_opta`` unchanged except the competitor alarm source (``_matched`` replaced). Each variant of
``eswa2024_reference_core.VARIANTS`` is stored as a row (method = variant, mode "published") in each fleet's
``matched`` list next to our matched rows. Pre-statement: ``experiments/eswa2024_reference_prestatement.md``.
"""

import importlib.util
from pathlib import Path

_d = Path(__file__).parent


def _load(name):
    s = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_opta = _load("types_wind_opta")
_m = _opta._m
_core = _load("eswa2024_reference_core")
Result = _m.Result


class Config(_opta.Config):
    competitors: list[str] = list(_core.VARIANTS)


def _matched(c, sc, b, competitors):
    """As ``types_wind._matched`` with the competitors replaced by the safeband variants (published row stored)."""
    units = b.ctx.units
    values = b.fold.X["Values"]
    pub = {n: c._alarm_out(c._units(b, _core.sb_alarms(values, b.n_hist, units, n).reindex(columns=units)))
           for n in competitors}  # fmt: skip

    def out_of(d_big):
        ep = _m._uae(b.ctx.hist, b.ctx.mon, d_big=d_big, groups="string")
        ep = ep[ep["unit"].isin(units) & (ep["type"] == "outage")]
        return c._alarm_out(c._units(b, _m.tc.alarm_frame(ep, b.ctx.mon.index, units)))

    false_at = {}

    def false_count(d):
        if d not in false_at:
            false_at[d] = int(sc.ticket_flags(c, b, out_of(d)[1])["false_ex"].sum())
        return false_at[d]

    rows = []
    for name in competitors:
        met, tk, es = _m._sb._metrics(c, sc, b, pub[name], None)
        rows.append(_m._sb.Row(method=name, mode="published", eps=None, knob=None,
                               params={"window": float(_core.SB_WINDOW), "q": 0.99735}, metrics=met, ok=None,
                               tickets=tk, episodes=es))  # fmt: skip
        target = int(met["n_false_exempt"])
        x, n = _m.tc.match_count(false_count, target, _m.D_BIG_BRACKET)
        m, tk, es = _m._sb._metrics(c, sc, b, out_of(x), None)
        ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
        rows.append(_m._sb.Row(method="outage_type", mode=f"matched:{name}", eps=None, knob=float(x),
                               params={"d_big": float(x), "target_false_exempt": float(target),
                                       "realised_false_exempt": float(n)}, metrics=m, ok=ok, tickets=tk,
                               episodes=es))  # fmt: skip
    return rows


def run(config):
    _m._matched = _matched
    return _opta.run(config)
