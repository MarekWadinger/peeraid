"""simple on the author's SolarEdge fleet (EXPLORATORY; the case study of ``research/results/case_study.md``).

Protocol of ``case_core``: 60 history rows, the rest monitored, strictly causal, unlabelled. Reports, for the
simple rule
at its fixed defaults, the sensitivity grid (never the headline) and rule_xy at its default: openings per
unit-year, the
share of openings on strings 1.3 / 1.5 (module share 24.3 %), worst day, worst week, and module 1.6.7 (first alarm, the
rule that opened it). The history has 60 rows, below W = 90: the warm-up is the whole history.
"""

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS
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
    n_valid_hist_days_median: float
    rows: list[dict[str, Any]]


def run(config: Config) -> Result:
    case = _sibling("case_core")
    sc = _sibling("simple_core")
    fold, _ = case.real_fold(config.history_days)
    ctx = case.c.context(fold)
    units = ctx.units
    window = ctx.mon.index
    rows = []

    def add(name: str, alarms: pd.DataFrame, params: dict[str, float], episodes: pd.DataFrame | None) -> None:
        a = alarms.reindex(columns=units).fillna(False).astype(bool)
        out = case.Out(name, "simple", None, a, case.c.as_tickets(a))
        m = case.summarise(out, window, units, None, tuple(config.hot_strings), config.story_module, config.cluster_min)
        story_rules: list[str] = []
        if episodes is not None and len(episodes):
            e = episodes[episodes["unit"] == config.story_module].sort_values("open")
            story_rules = [f"{pd.Timestamp(o).date()}:{r}" for o, r in zip(e["open"], e["rule"], strict=True)]
        rows.append({"method": name, "params": params, "metrics": m, "story_rules": story_rules,
                     "rule_counts": ({} if episodes is None else
                                     {str(k): int(v) for k, v in episodes[episodes["open"] >= window[0]]
                                      ["rule"].value_counts().items()})})  # fmt: skip

    p = {k: float(v) for k, v in sc.DEFAULTS.items()}
    ep = simple_rule_episodes(ctx.hist, ctx.mon, groups=fold.groups, **sc.DEFAULTS)
    add("simple", simple_rule(ctx.hist, ctx.mon, groups=fold.groups, **sc.DEFAULTS), p, ep)
    rx = PEER_METHODS["rule_xy"](ctx.hist, ctx.mon, threshold=None, groups=fold.groups, feature="Values")
    add("rule_xy", rx, {"x": 0.2}, None)
    for w in sc.SENS_W:
        for d in sc.SENS_D:
            for n in sc.SENS_N:
                q = {**sc.DEFAULTS, "window": w, "d_small": d, "n": n}
                ep = simple_rule_episodes(ctx.hist, ctx.mon, groups=fold.groups, **q)
                add(f"simple|W{w}|D{d}|n{n}", simple_rule(ctx.hist, ctx.mon, groups=fold.groups, **q),
                    {k: float(v) for k, v in q.items()}, ep)  # fmt: skip
    nv = ctx.hist["Values"].notna().sum()
    return Result(n_modules=len(units), hist_end=str(fold.hist_end.date()),
                  n_valid_hist_days_median=float(nv[units].median()), rows=rows)  # fmt: skip
