"""SolarEdge case study with the frozen option A alarm types (``journal_extras_prestatement.md``, part 2).

Harness of ``v6_case`` (``case_core.real_fold``: 60 history rows, the rest monitored, causal; the same competitors at
published settings and the 2021 method). Ours: outage type (rolling 90-day baseline) and persistent type (frozen
baseline), fleet-wide folding (``fleet_wide_events``), slow-loss report lines and data alarms. Unlabelled and
descriptive: no accuracy claim, nothing tuned on this fleet.
"""

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import PositiveInt

from anomalydetection.alarm_types import data_alarms, fleet_wide_events, slow_loss_reports, unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS, rule_xy_tickets


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    history_days: PositiveInt = 60
    story_module: str = "1.6.7"
    hot_strings: list[str] = ["1.3", "1.5"]
    cluster_min: PositiveInt = 3


class Result(ExperimentResult):
    n_modules: int
    hist_end: str
    n_monitored_rows: int
    rows: list[dict[str, Any]]
    ours_story: list[dict[str, Any]]


def _day(t: Any) -> str | None:
    return None if pd.isna(t) else str(pd.Timestamp(t).date())


def run(config: Config) -> Result:
    case = _sibling("case_core")
    tc = _sibling("types_core")
    fold, yframe = case.real_fold(config.history_days)
    ctx = case.c.context(fold)
    units = ctx.units
    window = ctx.mon.index
    H = len(ctx.hist)
    rows: list[dict[str, Any]] = []

    def add(
        name: str, alarms: pd.DataFrame, extra: dict[str, Any] | None = None, tickets: pd.DataFrame | None = None
    ) -> None:
        a = alarms.reindex(columns=units).fillna(False).astype(bool)
        out = case.Out(name, "journal", None, a, case.c.as_tickets(a) if tickets is None else tickets)
        m = case.summarise(out, window, units, None, tuple(config.hot_strings), config.story_module, config.cluster_min)
        rows.append({"method": name, "metrics": m, "types": extra or {}})

    # ours: frozen option A
    ep = unit_alarm_episodes(ctx.hist, ctx.mon, groups=fold.groups,
                             outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
    ep = ep[ep["unit"].isin(units)].reset_index(drop=True)
    mon = ep[ep["open"] >= window[0]]
    events, folded = fleet_wide_events(mon, list(units), groups=fold.groups)
    key = set(zip(folded["unit"], folded["open"], folded["type"], strict=True))
    is_folded = pd.Series([(u, o, t) in key for u, o, t in zip(ep["unit"], ep["open"], ep["type"], strict=True)])
    unf = ep[~is_folded.to_numpy()]
    da = data_alarms(fold.X, groups=fold.groups)
    da = da[da["unit"].isin(units) & (da["open"] >= window[0])]
    sl = slow_loss_reports(ctx.hist, ctx.mon, groups=fold.groups)
    mon_c = mon["type"].value_counts()
    fol_c = folded["type"].value_counts()
    types = {
        "n_outage_open": int(mon_c.get("outage", 0)), "n_persistent_open": int(mon_c.get("persistent", 0)),
        "n_folded_outage": int(fol_c.get("outage", 0)), "n_folded_persistent": int(fol_c.get("persistent", 0)),
        "n_events": len(events), "event_unit_alarms": [int(v) for v in events["n_unit_alarms"]],
        "event_days": [_day(v) for v in events["open"]], "event_groups": [str(v) for v in events["group"]],
        "n_data_alarms": len(da), "n_data_modules": int(da["unit"].nunique()),
        "n_slow_report_lines": int(sl["report"].sum()),
        "n_slow_report_modules": int(sl[sl["report"]]["unit"].nunique()),
        "n_slow_months": int(sl["month_end"].nunique()),
    }  # fmt: skip
    add("ours", tc.alarm_frame(unf, window, units), types)
    add("ours_unfolded", tc.alarm_frame(ep, window, units), types)
    # competitors and the 2021 method, as in v6_case
    xy = {"threshold": None, "groups": fold.groups, "feature": "Values"}
    add(
        "rule_xy",
        PEER_METHODS["rule_xy"](ctx.hist, ctx.mon, **xy),
        tickets=rule_xy_tickets(ctx.hist, ctx.mon, threshold=None, groups=fold.groups, feature="Values"),
    )
    add("peers_leloux", PEER_METHODS["peers_leloux"](ctx.hist, ctx.mon, threshold=None, groups=fold.groups,
                                                     feature="Values"))  # fmt: skip
    add("ali_peer_index", case._ali_alarms(fold, ctx, H))
    add("v2021", case.estimator_alarms("v2021", yframe, H, units, "K Nearest Neighbors", 0.0046, 3.0))
    s = config.story_module
    story = [
        {"type": t, "open": _day(o), "close": _day(c), "folded": bool(f), "carried_in": bool(o < window[0])}
        for u, o, c, t, f in zip(ep["unit"], ep["open"], ep["close"], ep["type"], is_folded, strict=True)
        if u == s
    ] + [{"type": "data", "open": _day(o), "close": _day(c), "folded": False, "carried_in": False}
         for u, o, c in zip(da["unit"], da["open"], da["close"], strict=True) if u == s]  # fmt: skip
    return Result(n_modules=len(units), hist_end=str(fold.hist_end.date()), n_monitored_rows=len(window), rows=rows,
                  ours_story=story)  # fmt: skip
