# type: ignore
"""Decoupled alarm types on the wind fleets (``research/ALARM_TYPES.md``): outage type and fleet-wide events.

Fleets: Hill of Towie 2016-2024 (one fleet), Penmanshiel (to 2023-12-31), Kelmarsh; the v6 folds (history = the first
year, forward only, operator status-log labels). Outage type: the outage rule alone at its pre-stated cut (D_big = 0.5),
scored by the same harness as the v6 rows (``simple_core`` / ``simple_bench``), so that the stored v6 competitor rows
are directly comparable (paired episodes). Fleet-wide events: >= 30 % of the fleet's units open an outage or persistent
alarm on one day; unit alarms folded per event. Grid / environment stop categories exist only in the Hill of Towie
loader (``load_hill_of_towie``); the Cubico loader (Penmanshiel, Kelmarsh) has none, so the fleet-wide check against
stops is run on Hill of Towie only. EXPLORATORY: every fleet was seen before; thresholds are ours.
"""

import time
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import fleet_wide_events
from anomalydetection.alarm_types import unit_alarm_episodes as _unit_alarm_episodes
from anomalydetection.datasets import EXTERNAL_DIR, HOT_HELDOUT, load_hill_of_towie
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")
SHARE = 0.3


D_BIG_BRACKET = (0.06, 1.5)
"""Bracket of the outage cut for the label-free match to a competitor's false-alarm count (d_small stays 0.05)."""


BASELINE = "frozen"
"""Set by ``run`` from ``Config.baseline``: A = "frozen", C = "rolling" (``baseline_fix_prestatement.md``)."""


def _uae(*a, **k):
    return _unit_alarm_episodes(*a, baseline=BASELINE, **k)


class Config(ExperimentConfig):
    baseline: str = "frozen"
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    competitors: list[str] = ["rule_xy", "peers_leloux", "v2021"]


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
    outage: _sb.Row
    matched: list[_sb.Row]
    n_outage_open: int
    n_persistent_open: int
    n_events: int
    n_folded_openings: int
    n_folded_outage: int
    n_folded_outage_in_fault: int
    event_sizes: list[int]
    event_days: list[int]
    stops: dict[str, Any]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


def _stop_truth(events: pd.DataFrame, index: pd.DatetimeIndex, units: list[str]) -> pd.DataFrame:
    """Day x unit bool: a grid / environment stop episode (``load_hill_of_towie``, longer than one day) is active."""
    ev = events[events["cls"].isin(["grid", "environment"])]
    out = pd.DataFrame(False, index=index, columns=units)
    for u, on, en in ev[["unit", "onset", "end"]].itertuples(index=False):
        if u in out.columns:
            out.loc[on:en, u] = True
    return out


def _hot_stops(index: pd.DatetimeIndex, units: list[str]) -> pd.DataFrame:
    parts = []
    for years, root in (
        ([2016, 2017, 2018, 2019], EXTERNAL_DIR / HOT_HELDOUT),
        ([2020, 2021, 2022, 2023, 2024], EXTERNAL_DIR),
    ):
        parts.append(load_hill_of_towie(years=years, root=root)[1])
    return _stop_truth(pd.concat(parts, ignore_index=True), index, units)


def _stop_check(events: pd.DataFrame, truth: pd.DataFrame, hist_end: pd.Timestamp) -> dict[str, Any]:
    """Group events against fleet-wide grid / environment stop days (>= SHARE of the units in a stop on one day)."""
    share = truth.mean(axis=1)
    runs = [r for r in tc.runs_of(share >= SHARE) if r[0] >= hist_end]
    g = pd.Timedelta(days=tc.GRACE)
    delays, matched_events = [], set()
    for a, z in runs:
        hit = events[(events["open"] >= a) & (events["open"] <= z + g)]
        if len(hit):
            delays.append(float((hit["open"].min() - a).days))
            matched_events |= set(hit.index)
    return {
        "n_truth_runs": len(runs),
        "n_truth_detected": len(delays),
        "delays": delays,
        "n_events_matched": len(matched_events),
        "units_in_stop_on_open_day": [float(truth.loc[o].sum()) if o in truth.index else float("nan")
                                       for o in events["open"]],
        "any_stop_day_share_of_units_max": float(share[share.index >= hist_end].max()),
    }  # fmt: skip


def _matched(c: Any, sc: Any, b: Any, competitors: list[str]) -> list[Any]:
    """Outage type with d_big set (log bisection, ``tc.match_count``) so that its exempt false-alarm count equals each
    competitor's published count on this fleet. The count uses the harness's own ticket flags, as in v6."""
    units = b.ctx.units
    v21 = _w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
    methods = {m.name: m for m in c.methods()}
    pub = {n: methods[n].nominal(b, c.PRIMARY_EPS) for n in competitors if n != "v2021"}
    pub["v2021"] = c._alarm_out(c._units(b, v21))

    def out_of(d_big: float) -> Any:
        ep = _uae(b.ctx.hist, b.ctx.mon, d_big=d_big, groups="string")
        ep = ep[ep["unit"].isin(units) & (ep["type"] == "outage")]
        return c._alarm_out(c._units(b, tc.alarm_frame(ep, b.ctx.mon.index, units)))

    rows = []
    false_at: dict[float, int] = {}

    def false_count(d: float) -> int:
        if d not in false_at:
            false_at[d] = int(sc.ticket_flags(c, b, out_of(d)[1])["false_ex"].sum())
        return false_at[d]

    for name in competitors:
        met, _, _ = _sb._metrics(c, sc, b, pub[name], None)
        target = int(met["n_false_exempt"])
        x, n = tc.match_count(false_count, target, D_BIG_BRACKET)
        m, tk, es = _sb._metrics(c, sc, b, out_of(x), None)
        ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
        rows.append(_sb.Row(method="outage_type", mode=f"matched:{name}", eps=None, knob=float(x),
                            params={"d_big": float(x), "target_false_exempt": float(target),
                                    "realised_false_exempt": float(n)}, metrics=m, ok=ok, tickets=tk,
                            episodes=es))  # fmt: skip
    return rows


def run(config: Config) -> Result:
    global BASELINE
    BASELINE = config.baseline
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units, hist_end = b.ctx.units, b.fold.hist_end
        ep = _uae(b.ctx.hist, b.ctx.mon, groups="string")
        ep = ep[ep["unit"].isin(units)]
        mon = ep[ep["open"] >= hist_end]
        frame = tc.alarm_frame(ep[ep["type"] == "outage"], b.ctx.mon.index, units)
        met, tk, es = _sb._metrics(c, sc, b, c._alarm_out(c._units(b, frame)), None)
        row = _sb.Row(method="outage_type", mode="published", eps=None, knob=None,
                      params={"d_big": 0.5, "window": 90.0}, metrics=met, ok=None, tickets=tk, episodes=es)  # fmt: skip
        matched = _matched(c, sc, b, config.competitors)
        events, folded = fleet_wide_events(mon, list(units), groups="string", share=SHARE)
        fo = folded[folded["type"] == "outage"]
        if len(fo):
            fl = sc.ticket_flags(c, b, fo[["unit", "open", "close"]].reset_index(drop=True))
            in_fault = int((~fl["false"]).sum())
        else:
            in_fault = 0
        stops = {}
        if name == "hot":
            truth = _hot_stops(b.fold.X.index, units)
            stops = _stop_check(events, truth, hist_end)
        fleets.append(Fleet(
            fleet=name, n_units=len(units), unit_years=float(b.ctx.unit_years), n_episodes=len(b.ctx.scored),
            months=list(b.ctx.months), units=list(units), cell_years=sc.cell_years(b), outage=row, matched=matched,
            n_outage_open=int((mon["type"] == "outage").sum()),
            n_persistent_open=int((mon["type"] == "persistent").sum()),
            n_events=len(events), n_folded_openings=len(folded), n_folded_outage=len(fo),
            n_folded_outage_in_fault=in_fault, event_sizes=[int(v) for v in events["n_unit_alarms"]],
            event_days=[int(v) for v in events["n_days"]], stops=stops,
        ))  # fmt: skip
    return Result(fleets=fleets, seconds=time.time() - t0)
