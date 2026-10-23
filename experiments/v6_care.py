"""v6 CARE: the simple rule under the existing native CARE harness (``care_native``), one farm per run.

Pipeline: ``research/PIPELINE_V6.md``. Only ``simple_rule`` (pre-stated defaults) is run; the stored AE, ``leloux_pub``
and ``rule_xy`` results of ``results/care_native*`` and ``results/care_repro`` are reused, nothing else is re-run.
The harness code is ``care_native.run`` unchanged: its daily-alarm step is replaced by the simple rule, and the 10-min
statistic it still computes is not used (``eps`` is empty). Alarm state -> 10-min steps with the one-day lag
(``broadcast_daily``, primary, causal); a dataset on which the rule cannot run predicts "all normal" (``status``).
"""

import importlib.util
from pathlib import Path
from typing import Literal

import pandas as pd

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
_sc = _sibling("simple_core")
_v6 = _sibling("v6_core")
Result = _cn.Result


class Config(ExperimentConfig):
    farm: Literal["A", "B", "C"]


def _daily_alarms(fold, unit, config, cfg, specs) -> dict[str, pd.Series]:
    ctx = _cn.c.context(fold)
    a = _sc.simple_alarms(ctx.hist, ctx.mon, fold.groups)
    v = _v6.v2021_alarms(fold.X["Values"], len(ctx.hist), ctx.units)
    return {
        "simple|eps=na": a.reindex(columns=ctx.units).fillna(False)[unit].astype(bool),
        "v2021|eps=na": v.reindex(columns=ctx.units).fillna(False)[unit].astype(bool),
    }


def run(config: Config) -> Result:
    _cn._daily_alarms = _daily_alarms
    _cn._keys = lambda cfg: [f"{m}|eps=na|lag={g}" for m in ("simple", "v2021") for g in (1, 0)]
    inner = _cn.Config(
        farm=config.farm, eps=[], amr_sb="sb|W60|fz1|xs1|n5|m7", amr_fast="fast|W30|fz1|xs1|n5|m7",
        ctl_key="block|g1|kmin1|kmax5|n2|od7",
    )  # fmt: skip
    return _cn.run(inner)
