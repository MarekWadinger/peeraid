# type: ignore
# ruff: noqa: E501
"""Analysis J (``review_analyses_prestatement.md``): the final method (option A alarm types) under the CARE protocol.

The harness code is ``care_native.run`` unchanged, as ``v6_care`` did for the combined rule; only its daily-alarm step is
replaced: ``optA_union`` = the unit's outage (rolling baseline) OR persistent (frozen baseline) alarm, ``optA_outage`` =
the outage type alone, both at the library defaults (window 90, d_big 0.5, d_small 0.05, n 7). Alarm state -> 10-minute
steps with the one-day lag (``broadcast_daily``, primary, causal); a dataset on which the rule cannot run predicts "all
normal" (``status``). EXPLORATORY: every CARE farm was seen before.
"""

import importlib.util
from pathlib import Path
from typing import Literal

import pandas as pd

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cn = _sibling("care_native")
_tc = _sibling("types_core")
Result = _cn.Result


class Config(ExperimentConfig):
    farm: Literal["A", "B", "C"]


def _daily_alarms(fold, unit, config, cfg, specs) -> dict[str, pd.Series]:
    ctx = _cn.c.context(fold)
    ep = unit_alarm_episodes(
        ctx.hist, ctx.mon, groups=fold.groups, outage_baseline="rolling", persistent_baseline="frozen"
    )
    ep = ep[ep["unit"].isin(ctx.units)]
    out = {}
    for key, sel in (("optA_union", ep), ("optA_outage", ep[ep["type"] == "outage"])):
        frame = _tc.alarm_frame(sel, ctx.mon.index, ctx.units)
        out[f"{key}|eps=na"] = frame[unit].astype(bool)
    return out


def run(config: Config) -> Result:
    _cn._daily_alarms = _daily_alarms
    _cn._keys = lambda cfg: [f"{m}|eps=na|lag={g}" for m in ("optA_union", "optA_outage") for g in (1, 0)]
    inner = _cn.Config(
        farm=config.farm, eps=[], amr_sb="sb|W60|fz1|xs1|n5|m7", amr_fast="fast|W30|fz1|xs1|n5|m7",
        ctl_key="block|g1|kmin1|kmax5|n2|od7",
    )  # fmt: skip
    return _cn.run(inner)
