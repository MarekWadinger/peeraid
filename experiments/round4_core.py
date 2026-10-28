# type: ignore
# ruff: noqa: E501
"""Shared helpers of the round-4 reviewer analyses (``research/results/review_round4.md``). Not an experiment (no TOML).

POST HOC and EXPLORATORY: every fleet and year was seen before. Option A frozen; nothing tuned. Built on ``review_core``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import data_alarms, fleet_wide_events, slow_loss_reports, unit_alarm_episodes


def sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = sibling("review_core")
tc, _sb, _w6, Row = rc.tc, rc._sb, rc._w6, rc.Row
GRACE = 2
SHARE = 0.3


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FaultInfo(_S):
    unit: str
    onset: str
    end: str
    days: int
    detected: bool
    first_open: str | None
    open_before_end: bool | None
    remaining_days: int | None
    miss_class: str | None


class Workload(_S):
    unit_years: float
    n_mon_days: int
    n_data_alarms: int
    n_data_units: int
    n_slow_report_lines: int
    n_slow_units: int
    n_slow_months: int
    n_events: int
    n_outage_open: int
    n_persistent_open: int
    n_folded_outage: int
    n_folded_outage_in_fault: int
    n_folded_persistent: int
    event_sizes: list[int]


def counts_of(c, sc, b, out) -> dict[str, int]:
    """Total openings, raw false, exempt false of a ticket table on the monitored window."""
    fl = sc.ticket_flags(c, b, out[1])
    return {"total": int(len(fl)), "raw": int(fl["false"].sum()), "exempt": int(fl["false_ex"].sum())}


def match_on(c, sc, b, make_out, target: int, bracket, kind: str):
    """Like ``rc.match`` but the count is ``kind`` in {total, raw, exempt}."""
    outs, counts = {}, {}

    def count(x: float) -> int:
        if x not in outs:
            outs[x] = make_out(x)
            counts[x] = counts_of(c, sc, b, outs[x])[kind]
        return counts[x]

    x, n = tc.match_count(count, target, bracket)
    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
    return x, n, ok, outs[x]


def fault_info(b, sim, out, thr: float, det) -> list[FaultInfo]:
    """Per scored fault: detection by a new opening, first opening, position of it against the stop end (L8) and, for misses,
    the class (L4): i alarm open on the day before the onset; ii no valid enabled day in [onset, end + 2 d]; iii x never below
    the cut on a valid day of the window; iv other."""
    a = out[0].reindex(columns=b.ctx.units).fillna(False).astype(bool)
    tk = out[1]
    idx = sim.index
    res = []
    for k, (u, on, en) in enumerate(b.ctx.scored[["unit", "onset", "end"]].itertuples(index=False)):
        lim = en + pd.Timedelta(days=GRACE)
        mine = tk[tk["unit"] == u]["open"]
        hit = mine[(mine >= on) & (mine <= lim)]
        first = hit.min() if len(hit) else None
        det_k = bool(det[k])
        before = rem = cls = None
        if first is not None:
            before = bool(first <= en)
            rem = int((en - first).days) if before else None
        else:
            prev = on - pd.Timedelta(days=1)
            if prev in a.index and u in a.columns and bool(a.loc[prev, u]):
                cls = "i_open_at_onset"
            else:
                j = sim.cols.index(u)
                sel = (idx >= on) & (idx <= lim)
                x, en_ok = sim.x[sel, j], sim.en[sel, j]
                valid = ~np.isnan(x) & en_ok
                if not valid.any():
                    cls = "ii_no_valid_day"
                elif not (x[valid] < -thr).any():
                    cls = "iii_x_above_cut"
                else:
                    cls = "iv_other"
        if det_k != (first is not None):
            raise RuntimeError("detection flag disagrees with the opening table")
        res.append(FaultInfo(unit=str(u), onset=str(on.date()), end=str(en.date()), days=int((en - on).days) + 1,
                             detected=det_k, first_open=None if first is None else str(first.date()),
                             open_before_end=before, remaining_days=rem, miss_class=cls))  # fmt: skip
    return res


def workload(b, units) -> Workload:
    """L9 / L7 counts of the final method on a bench ``b`` (monitored window only)."""
    hist_end = b.fold.hist_end
    full = unit_alarm_episodes(
        b.ctx.hist, b.ctx.mon, groups="string", outage_baseline="rolling", persistent_baseline="frozen"
    )
    full = full[full["unit"].isin(units)]
    mon = full[full["open"] >= hist_end]
    events, folded = fleet_wide_events(mon, list(units), groups="string", share=SHARE)
    fo = folded[folded["type"] == "outage"]
    in_fault = 0
    if len(fo):
        sc = _sb._core()
        c = sc.bench_core()
        fl = sc.ticket_flags(c, b, fo[["unit", "open", "close"]].reset_index(drop=True))
        in_fault = int((~fl["false"]).sum())
    da = data_alarms(b.fold.X, groups="string")
    da = da[da["unit"].isin(units) & (da["open"] >= hist_end)]
    sl = slow_loss_reports(b.ctx.hist, b.ctx.mon, groups="string")
    sl = sl[sl["report"] & sl["unit"].isin(units)]
    return Workload(unit_years=float(b.ctx.unit_years), n_mon_days=len(b.ctx.mon.index), n_data_alarms=len(da),
                    n_data_units=int(da["unit"].nunique()), n_slow_report_lines=len(sl),
                    n_slow_units=int(sl["unit"].nunique()), n_slow_months=int(sl["month_end"].nunique()),
                    n_events=len(events), n_outage_open=int((mon["type"] == "outage").sum()),
                    n_persistent_open=int((mon["type"] == "persistent").sum()), n_folded_outage=len(fo),
                    n_folded_outage_in_fault=in_fault, n_folded_persistent=int((folded["type"] == "persistent").sum()),
                    event_sizes=[int(v) for v in events["n_unit_alarms"]])  # fmt: skip


def folded_variants(c, sc, b, units, sim_out_fn):
    """L7: the outage type with folding applied. Returns (strict metrics row, lenient dict). ``sim_out_fn(ep)`` = rc.out_of."""
    hist_end = b.fold.hist_end
    full = unit_alarm_episodes(
        b.ctx.hist, b.ctx.mon, groups="string", outage_baseline="rolling", persistent_baseline="frozen"
    )
    full = full[full["unit"].isin(units)].reset_index(drop=True)
    mon = full[full["open"] >= hist_end]
    events, folded = fleet_wide_events(mon, list(units), groups="string", share=SHARE)
    fo = folded[folded["type"] == "outage"].reset_index(drop=True)
    drop_keys: set = set()
    ev_with_false = 0
    if len(fo):
        fl = sc.ticket_flags(c, b, fo[["unit", "open", "close"]].reset_index(drop=True))
        fo = fo.assign(false_ex=fl["false_ex"].to_numpy())
        for ev in events.itertuples():
            m = fo[(fo["group"] == ev.group) & (fo["open"] >= ev.open) & (fo["open"] < ev.close)].sort_values(
                ["open", "unit"]
            )
            if not len(m):
                continue
            drop_keys |= set(zip(m["unit"].iloc[1:], m["open"].iloc[1:], strict=True))
            ev_with_false += int(m["false_ex"].any())
    ep_out = full[full["type"] == "outage"]
    keep = [(u, o) not in drop_keys for u, o in zip(ep_out["unit"], ep_out["open"], strict=True)]
    out = sim_out_fn(ep_out[keep])
    unf = sim_out_fn(ep_out)
    false_unf = int(sc.ticket_flags(c, b, unf[1])["false_ex"].sum())
    folded_false = int(fo["false_ex"].sum()) if len(fo) else 0
    lenient_false = false_unf - folded_false + ev_with_false
    return out, {"n_events": len(events), "n_folded_outage": len(fo), "n_dropped": len(drop_keys),
                 "false_exempt_unfolded": false_unf, "false_exempt_folded_openings": folded_false,
                 "events_with_false_opening": ev_with_false, "false_exempt_lenient": lenient_false}  # fmt: skip
