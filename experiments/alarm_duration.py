# type: ignore
"""Alarm duration on injected persistent steps: frozen (A) versus rolling (C) baseline.

Pre-statement: ``alarm_duration_prestatement.md``.

Same fleets, seeds, injections (``simple_inject._inject``, step drawn first from ``default_rng(seed)`` as in
``types_pv``) and rule settings; only ``baseline`` differs. Per step: share of valid days from onset to the end
covered by an open alarm of the outage or persistent type (union), and days from onset until that alarm run closes
while the fault is on.
EXPLORATORY.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


si = _sibling("simple_inject")
HIST = si.HIST


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    variants: dict[str, str] = {"A": "frozen", "C": "rolling"}
    per_step: int = 2


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str
    fleet: str
    seed: int
    unit: str
    depth: float
    valid_days: int
    covered_days: int
    opened: bool
    closes: bool
    days_to_close: int | None


class Result(ExperimentResult):
    steps: list[Step]


def _score(ep: pd.DataFrame, idx: pd.DatetimeIndex, f: tuple, valid: np.ndarray) -> dict:
    u, _, _, _, on, end = f
    alarm = np.zeros(len(idx), dtype=bool)
    mine = ep[(ep["unit"] == u) & ep["type"].isin(["outage", "persistent"])]
    for o, c in zip(mine["open"], mine["close"], strict=True):
        alarm[idx.get_loc(o) : (len(idx) if pd.isna(c) else idx.get_loc(c))] = True
    fd = valid[on : end + 1]
    seg = alarm[on : end + 1]
    days = np.flatnonzero(seg)
    first_run_end = None
    if len(days):  # merged run containing the first alarm day on/after onset
        j = int(days[0])
        while j < len(seg) and seg[j]:
            j += 1
        first_run_end = j  # offset of the first day not under alarm; len(seg) if never closes
    closes = first_run_end is not None and first_run_end < len(seg)
    return {"valid_days": int(fd.sum()), "covered_days": int(seg[fd].sum()), "opened": bool(len(days)),
            "closes": bool(closes), "days_to_close": int(first_run_end) if closes else None}  # fmt: skip


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step)
    out = []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        for seed in config.seeds:
            Y, fl = si._inject(X, "step", np.random.default_rng(seed), ok, icfg)
            valid = Y["Values"].notna()
            for name, base in config.variants.items():
                ep = unit_alarm_episodes(Y.iloc[:HIST], Y.iloc[HIST:], groups="string", baseline=base)
                ep = ep[ep["unit"].isin(ok)]
                for f in fl:
                    out.append(Step(variant=name, fleet=fleet, seed=seed, unit=f[0], depth=f[2],
                                    **_score(ep, Y.index, f, valid[f[0]].to_numpy())))  # fmt: skip
    return Result(steps=out)
