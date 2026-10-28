# type: ignore
# ruff: noqa: E501
"""Round-4 L5: ESWA 2024 reference row (safeband, safeband_deficit) on injected PV faults under both credit rules.

Same fleets, seeds, injections, eligible units and alarms as ``eswa2024_reference_pv`` (``eswa2024_reference_core.sb_alarms``);
every fault is recorded under the existing rule (alarm already open counts) and the strict rule (a NEW opening in the window,
``simple_inject._score`` field ``new_opening``). Ours is read from the stored ``review_pv_*`` runs (same scoring). POST HOC, EXPLORATORY.
"""

import importlib.util
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name):
    s = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_core = _load("eswa2024_reference_core")
_rp = _load("review_pv_core")
si, v6p = _rp.si, _rp.v6p
HIST = si.HIST


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    per_step: int = 2
    per_ramp: int = 2
    per_outage: int = 4


class Fault(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    fleet: str
    seed: int
    method: str
    kind: str
    detected: bool
    new_opening: bool
    delay: float | None


class Result(ExperimentResult):
    faults: list[Fault]


def run(config: Config) -> Result:
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    faults = []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                valid = Y["Values"].notna()
                for v in _core.VARIANTS:
                    a = _core.sb_alarms(Y["Values"], HIST, list(Y["Values"].columns), v)
                    ep = v6p._episodes_alarms(a)
                    for f in fl:
                        r = si._score(ep, Y.index, f, valid[f[0]].to_numpy(), 1.0)
                        faults.append(Fault(fleet=fleet, seed=seed, method=v, kind=kind, detected=bool(r["detected"]),
                                            new_opening=bool(r["new_opening"]), delay=r["delay"]))  # fmt: skip
    return Result(faults=faults)
