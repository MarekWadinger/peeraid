"""v6 case study: the author's SolarEdge fleet, descriptive (no labels, no accuracy claim).

Pipeline: ``research/PIPELINE_V6.md``. Harness = ``case_core`` / ``simple_case`` (60 history rows, the rest monitored,
causal): openings per unit-year, modules alarmed, share on strings 1.3 / 1.5, worst day / week, module 1.6.7. Methods
at their published settings: the simple rule (pre-stated defaults), ``rule_xy``, ``peers_leloux``, Ali peer index.
The history has 60 rows, below W = 90: the warm-up of the simple rule is the whole history.
"""

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS, rule_xy_tickets
from anomalydetection.simple_rule import simple_rule, simple_rule_episodes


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
    n_valid_hist_days_median: float
    rows: list[dict[str, Any]]


def run(config: Config) -> Result:
    case = _sibling("case_core")
    sc = _sibling("simple_core")
    fold, yframe = case.real_fold(config.history_days)
    ctx = case.c.context(fold)
    units = ctx.units
    window = ctx.mon.index
    H = len(ctx.hist)
    rows = []

    def add(
        name: str, alarms: pd.DataFrame, episodes: pd.DataFrame | None = None, tickets: pd.DataFrame | None = None
    ) -> None:
        a = alarms.reindex(columns=units).fillna(False).astype(bool)
        out = case.Out(name, "v6", None, a, case.c.as_tickets(a) if tickets is None else tickets)
        m = case.summarise(out, window, units, None, tuple(config.hot_strings), config.story_module, config.cluster_min)
        counts = (
            {}
            if episodes is None
            else {str(k): int(v) for k, v in episodes[episodes["open"] >= window[0]]["rule"].value_counts().items()}
        )
        rows.append({"method": name, "metrics": m, "rule_counts": counts})  # fmt: skip

    ep = simple_rule_episodes(ctx.hist, ctx.mon, groups=fold.groups, **sc.DEFAULTS)
    add("simple", simple_rule(ctx.hist, ctx.mon, groups=fold.groups, **sc.DEFAULTS), ep)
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
    nv = ctx.hist["Values"].notna().sum()
    return Result(n_modules=len(units), hist_end=str(fold.hist_end.date()), n_monitored_rows=len(window),
                  n_valid_hist_days_median=float(nv[units].median()), rows=rows)  # fmt: skip
