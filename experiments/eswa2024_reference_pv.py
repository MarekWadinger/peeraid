# type: ignore
"""ESWA 2024 reference row on injected PV faults: frozen option A at the row's clean-fleet openings.

Harness = ``types_pv_opta`` with the competitors replaced by the safeband variants (the clean-fleet opening count of the
variant sets our knob, as for the competitors). The variants' own fault records (same injections, same scoring as the
stored ``v6_pv`` rows) are added as ``ref_faults`` / ``ref_copies`` / ``ref_clean``.
Pre-statement: ``experiments/eswa2024_reference_prestatement.md``.
"""

import importlib.util
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

_d = Path(__file__).parent


def _load(name):
    s = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_opta = _load("types_pv_opta")
_m = _opta._m
_core = _load("eswa2024_reference_core")
si, v6p = _m.si, _m.v6p
HIST = si.HIST


class Config(_opta.Config):
    pass


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RefClean(_S):
    fleet: str
    method: str
    n_open: int
    n_units: int
    unit_years: float


class Result(_m.Result):
    ref_faults: list[v6p.Fault]
    ref_copies: list[v6p.Copy]
    ref_clean: list[RefClean]


def _episodes(X, ok, variant):
    a = _core.sb_alarms(X["Values"], HIST, list(X["Values"].columns), variant)
    return v6p._episodes_alarms(a)


def _published(X, _cfg):
    return {v: _episodes(X, list(X["Values"].columns), v) for v in _core.VARIANTS}


def run(config):
    _m.COMPETITORS = tuple(_core.VARIANTS)
    v6p._published = _published
    res = _opta.run(config)
    icfg = si.Config(per_step=config.per_step, per_ramp=config.per_ramp, per_outage=config.per_outage)
    faults, copies, clean = [], [], []
    for fleet in config.fleets:
        X = si._load(fleet)
        ok = si._eligible(X)
        uy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
        for v, ep in _published(X, None).items():
            clean.append(RefClean(fleet=fleet, method=v, n_open=v6p._count(ep, X, ok), n_units=len(ok), unit_years=uy))
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = si._inject(X, kind, rng, ok, icfg)
                valid = Y["Values"].notna()
                for v, ep in _published(Y, None).items():
                    for f in fl:
                        r = si._score(ep, Y.index, f, valid[f[0]].to_numpy(), 1.0)
                        faults.append(v6p.Fault(fleet=fleet, seed=seed, method=v, kind=kind, depth=f[2],
                                                duration=f[3], detected=r["detected"], delay=r["delay"]))  # fmt: skip
                    ne, nt = v6p._covers(ep, Y.index, fl, ok)
                    copies.append(v6p.Copy(fleet=fleet, seed=seed, method=v, kind=kind, n_episodes=ne, n_true=nt))
    return Result(**res.model_dump(), ref_faults=faults, ref_copies=copies, ref_clean=clean)
