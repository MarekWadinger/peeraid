# type: ignore
"""simple on injected faults: PVDAQ 9069 and 7333 (EXPLORATORY; pre-statement ``simple_prestatement.md``, H3).

History = the first 365 days, follow-up = the next 365 days (both fleets truncated to 730 days). Per seed and
fleet, three fleet copies, each with faults on distinct randomly drawn units (>= 200 valid history days, > 90 % valid
follow-up days): steps of 5, 10, 20, 30 % (2 each; yield x (1 - depth) from onset, persistent), ramps of 90, 180, 365
days to a final depth of 10 and 30 % (2 each; linear, then flat), outages of 1 and 2 days with yield 0 (4 each, onset
anywhere in the follow-up). Step / ramp onset = a random day in the first 30 follow-up days. Methods: the simple rule at
its fixed defaults and rule_xy at its default (context). Per fault: detected, delay (ADT), the share of fault days under
alarm, the rule that opened the first alarm. Clean-fleet openings per unit-year of each method are recorded too.
"""

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, PositiveInt

from anomalydetection.datasets import load_pvdaq_9069, load_pvdaq_fleet
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import rule_xy_split
from anomalydetection.simple_rule import ramp_masking_bound, simple_rule_episodes

HIST = 365
FOLLOW = 365
STEP_DEPTHS = (0.05, 0.10, 0.20, 0.30)
RAMP_DURS = (90, 180, 365)
RAMP_DEPTHS = (0.10, 0.30)
GRACE = 2
RAMP_SLACK = 14


class Config(ExperimentConfig):
    fleets: list[str] = ["9069", "7333"]
    window: PositiveInt = 90
    d_small: float = 0.05
    d_big: float = 0.5
    n: PositiveInt = 7
    per_step: PositiveInt = 2
    per_ramp: PositiveInt = 2
    per_outage: PositiveInt = 4


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fault(_S):
    fleet: str
    seed: int
    method: str
    kind: str
    depth: float
    duration: int
    slope: float
    s_over_sstar: float
    detected: bool
    new_opening: bool
    delay: float | None
    absorbed: bool | None
    share_under_alarm: float
    first_rule: str | None


class Clean(_S):
    fleet: str
    method: str
    n_open: int
    unit_years: float


class Result(ExperimentResult):
    window: int
    d_small: float
    s_star_per_day: float
    n_units: dict[str, int]
    faults: list[Fault]
    clean: list[Clean]


def _load(name: str) -> pd.DataFrame:
    X = load_pvdaq_9069() if name == "9069" else load_pvdaq_fleet("7333")  # type: ignore[arg-type]
    return X.iloc[: HIST + FOLLOW]


def _eligible(X: pd.DataFrame) -> list[str]:
    v = X["Values"]
    return [
        str(u) for u in v.columns if v[u].iloc[:HIST].notna().sum() >= 200 and v[u].iloc[HIST:].notna().mean() > 0.9
    ]


def _inject(
    X: pd.DataFrame, kind: str, rng: np.random.Generator, ok: list[str], cfg: Config
) -> tuple[pd.DataFrame, list]:
    """(injected frame, faults as (unit, kind, depth, duration, onset index, end index))."""
    if kind == "step":
        spec = [(d, 0) for d in STEP_DEPTHS for _ in range(cfg.per_step)]
    elif kind == "ramp":
        spec = [(d, T) for T in RAMP_DURS for d in RAMP_DEPTHS for _ in range(cfg.per_ramp)]
    else:
        spec = [(1.0, T) for T in (1, 2) for _ in range(cfg.per_outage)]
    units = rng.choice(ok, size=len(spec), replace=False)
    Y = X.copy()
    faults = []
    n = len(X)
    for u, (depth, T) in zip(units, spec, strict=True):
        col = ("Values", str(u))
        if kind == "outage":
            on = HIST + int(rng.integers(0, FOLLOW - T))
            f = np.ones(n)
            f[on : on + T] = 0.0
            end = on + T - 1
        else:
            on = HIST + int(rng.integers(0, 30))
            f = np.ones(n)
            if kind == "step":
                f[on:] = 1 - depth
                end = n - 1
            else:
                k = np.arange(n - on)
                f[on:] = 1 - depth * np.minimum(k / T, 1.0)
                end = n - 1
        Y[col] = Y[col] * f
        faults.append((str(u), kind, depth, T, on, end))
    return Y, faults


def _episodes_xy(X: pd.DataFrame) -> pd.DataFrame:
    """Episodes of the duration rule: one per run of its minor rule and one per run of its major rule."""
    minor, major = rule_xy_split(X.iloc[:HIST], X.iloc[HIST:], threshold=None, groups="string", feature="Values")
    rows = []
    for a in (minor, major):
        for u in a.columns:
            s = a[u].to_numpy(dtype=bool)
            d = np.diff(np.concatenate([[0], s.astype(int), [0]]))
            for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
                rows.append((u, a.index[i], a.index[j] if j < len(a) else pd.NaT, "xy", 0.0))
    return pd.DataFrame(rows, columns=["unit", "open", "close", "rule", "x_open"]).sort_values(
        ["unit", "open"], kind="stable", ignore_index=True
    )


def _score(ep: pd.DataFrame, idx: pd.DatetimeIndex, fault: tuple, valid: np.ndarray, s_star: float) -> dict[str, Any]:
    u, kind, depth, T, on, end = fault
    mine = ep[ep["unit"] == u]
    alarm = np.zeros(len(idx), dtype=bool)
    for o, c in zip(mine["open"], mine["close"], strict=True):
        i = idx.get_loc(o)
        j = len(idx) if pd.isna(c) else idx.get_loc(c)
        alarm[i:j] = True
    lim = end + GRACE if kind == "outage" else (on + T + RAMP_SLACK if kind == "ramp" else len(idx) - 1)
    lim = min(lim, len(idx) - 1)
    days = np.flatnonzero(alarm[on : lim + 1])  # an alarm already open at the onset counts (delay 0)
    detected = len(days) > 0
    first = idx[on + int(days[0])] if detected else None
    fresh = bool(((mine["open"] >= idx[on]) & (mine["open"] <= idx[lim])).any())
    rule = None
    if detected:
        cover = mine[(mine["open"] <= first) & (mine["close"].isna() | (mine["close"] > first))]
        rule = str(cover["rule"].iloc[0]) if len(cover) else None
    fd = valid[on : end + 1]
    share = float(alarm[on : end + 1][fd].mean()) if fd.any() else float("nan")
    slope = depth / T if kind == "ramp" else float("nan")
    return {"detected": detected, "new_opening": fresh, "delay": float(days[0]) if detected else None,
            "absorbed": (not detected) if kind == "ramp" else None, "share_under_alarm": share,
            "first_rule": rule, "slope": slope,
            "s_over_sstar": slope / s_star if kind == "ramp" else float("nan")}  # fmt: skip


def run(config: Config) -> Result:
    s_star = ramp_masking_bound(config.d_small, config.window)
    faults: list[Fault] = []
    clean: list[Clean] = []
    n_units: dict[str, int] = {}
    kw = {"window": config.window, "d_big": config.d_big, "d_small": config.d_small, "n": config.n, "groups": "string"}
    for fleet in config.fleets:
        X = _load(fleet)
        ok = _eligible(X)
        n_units[fleet] = len(ok)
        ux = {"simple": simple_rule_episodes(X.iloc[:HIST], X.iloc[HIST:], **kw), "rule_xy": _episodes_xy(X)}
        uy = float(X["Values"].iloc[HIST:][ok].notna().to_numpy().sum() / 365.25)
        for m, ep in ux.items():
            e = ep[(ep["open"] >= X.index[HIST]) & ep["unit"].isin(ok)]
            clean.append(Clean(fleet=fleet, method=m, n_open=len(e), unit_years=uy))
        for seed in config.seeds:
            rng = np.random.default_rng(seed)
            for kind in ("step", "ramp", "outage"):
                Y, fl = _inject(X, kind, rng, ok, config)
                valid = Y["Values"].notna()
                for m, ep in (("simple", simple_rule_episodes(Y.iloc[:HIST], Y.iloc[HIST:], **kw)),
                              ("rule_xy", _episodes_xy(Y))):  # fmt: skip
                    for f in fl:
                        sc = _score(ep, Y.index, f, valid[f[0]].to_numpy(), s_star)
                        faults.append(
                            Fault(fleet=fleet, seed=seed, method=m, kind=kind, depth=f[2], duration=f[3], **sc)
                        )
    return Result(window=config.window, d_small=config.d_small, s_star_per_day=s_star, n_units=n_units, faults=faults,
                  clean=clean)  # fmt: skip
