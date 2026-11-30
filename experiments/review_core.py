# ruff: noqa: E501
"""Shared helpers of the review analyses (``review_analyses_prestatement.md``). Not an experiment (no TOML).

Labelled ablations of the frozen option A outage alarm, built only from library parts (``simple_rule._prepare`` /
``_simulate``, ``alarm_types._machine``): a variable on-delay and a no-baseline variant. The library is not changed. With
``on_delay=1`` and the rolling baseline ``Sim.episodes`` reproduces ``unit_alarm_episodes(outage_baseline="rolling")``
exactly (checked in ``review_wind``). EXPLORATORY: every fleet was seen before.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.alarm_types import _machine
from anomalydetection.simple_rule import _prepare, _simulate


def sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = sibling("types_core")
_sb = sibling("simple_bench")
_w6 = sibling("v6_wind")
Row = _sb.Row
BRACKET = (0.06, 1.5)
BRACKET_EXT = (0.06, 3.0)
D_SMALL_BRACKET = (0.002, 0.5)


class Sim:
    """Peer residuals of one fleet fold with the rolling baseline x = d - b computed once (window 90, d_small 0.05, n 7)."""

    def __init__(self, b, window: int = 90, d_small: float = 0.05, n: int = 7) -> None:
        r, n_hist = _prepare(b.ctx.hist, b.ctx.mon, 0.5, d_small, "string", "Values")
        self.index, self.cols, self.n_hist = r.index, list(r.columns), n_hist
        self.d = r.to_numpy(dtype=float)
        self.x = _simulate(self.d, n_hist, window, 0.5, d_small, n, freeze=False)[2]
        valid = ~np.isnan(self.d)
        self.en = (np.cumsum(valid, axis=0) > window) | (np.arange(len(r))[:, None] >= n_hist)

    def episodes(self, thr: float, on_delay: int = 1, baseline: bool = True) -> pd.DataFrame:
        """Outage episodes: opens on the ``on_delay``-th consecutive valid day with value < -thr, closes on the first valid
        day with value >= -thr. ``baseline`` False: the value is the peer residual d (no per-unit baseline)."""
        xs = self.x if baseline else self.d
        rows = []
        for j, unit in enumerate(self.cols):
            xj = xs[:, j]
            pos = np.flatnonzero(~np.isnan(xj))
            if not len(pos):
                continue
            xv, en = xj[pos], self.en[pos, j]
            cond = en & (xv < -thr)
            idx = np.arange(len(cond))
            last_zero = np.maximum.accumulate(np.where(cond, -1, idx))
            run = (idx - last_zero) * cond
            opens, closes = _machine(run >= on_delay, xv >= -thr)
            rows += [
                (unit, self.index[pos[o]], pd.NaT if cl is None else self.index[pos[cl]], "outage")
                for o, cl in zip(opens, closes, strict=True)
            ]
        return pd.DataFrame(rows, columns=["unit", "open", "close", "type"])


def out_of(c, b, ep: pd.DataFrame):
    units = b.ctx.units
    ep = ep[ep["unit"].isin(units)] if len(ep) else ep
    return c._alarm_out(c._units(b, tc.alarm_frame(ep, b.ctx.mon.index, units)))


def false_count(c, sc, b, out) -> int:
    return int(sc.ticket_flags(c, b, out[1])["false_ex"].sum())


def match(c, sc, b, make_out, target: int, bracket: tuple[float, float]):
    """Cut (``tc.match_count``) whose exempt false count is closest to ``target``. Returns (x, realised, ok, out)."""
    outs, counts = {}, {}

    def count(x: float) -> int:
        if x not in outs:
            outs[x] = make_out(x)
            counts[x] = false_count(c, sc, b, outs[x])
        return counts[x]

    x, n = tc.match_count(count, target, bracket)
    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
    return x, n, ok, outs[x]


RULE_XY_BRACKET = (0.03, 1.0)  # the duration rule's factor bracket of review26_r1


def rule_xy_out(c, sc, b, budget: float | None):
    """The duration rule's output at its published setting, or (``budget`` given) with its one factor on both deficits
    tuned, as in review26_r1, to round(budget x unit-years) exempt false alarms. Callers that match ours to the duration
    rule's count then sit at that budget; their mode labels still read ``matched:rule_xy``."""
    rx = next(m for m in c.methods() if m.name == "rule_xy")
    if budget is None:
        return rx.nominal(b, c.PRIMARY_EPS)
    target = round(budget * float(b.ctx.unit_years))
    return match(c, sc, b, lambda x: rx.knob(b, c.PRIMARY_EPS, x), target, RULE_XY_BRACKET)[3]


def start_under_open(b, out, det) -> dict[str, float]:
    """Faults whose unit's alarm is already on the day before the onset (alarm frame ``out[0]``): count, share, and how many
    of the undetected faults are among them."""
    a = out[0].reindex(columns=b.ctx.units).fillna(False).astype(bool)
    sc = b.ctx.scored
    under = np.array(
        [bool(prev in a.index and u in a.columns and a.loc[prev, u])
         for u, prev in zip(sc["unit"], sc["onset"] - pd.Timedelta(days=1), strict=True)],
        dtype=bool,
    )  # fmt: skip
    missed = ~np.asarray(det, dtype=bool)
    return {"n_start_open": float(under.sum()), "share_start_open": float(under.mean()) if len(under) else float("nan"),
            "n_missed": float(missed.sum()), "n_missed_start_open": float((missed & under).sum())}  # fmt: skip


def add(rows: list, c, sc, b, method: str, mode: str, out, knob=None, params=None, ok=None, under: bool = True) -> dict:
    met, _, es = _sb._metrics(c, sc, b, out, None)
    p = dict(params or {})
    if under:
        p |= start_under_open(b, out, es["det"])
    rows.append(
        Row(method=method, mode=mode, eps=None, knob=knob, params=p, metrics=met, ok=ok, tickets={}, episodes=es)
    )
    return met
