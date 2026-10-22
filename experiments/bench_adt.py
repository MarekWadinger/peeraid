"""Skomedal 2021 protocol transferred to PVDAQ 9069: average detection time ADT_delta of step faults (own metric).

Skomedal et al. (IEEE JPV 11(3)) inject step faults of size delta x MAD_j into in-control strings from day 366 on and
report the average detection time ADT_delta under a false-positive limit; their data are private, so this is the
protocol on an open fleet, not a reproduction. Here: PVDAQ 9069 (239 strings, 2019-2020, peers = combiner), history =
the first 365 days, a step of delta x MAD_j (MAD_j = MAD of the string's relative yield to its peer median over the
history; the yield falls to max(0, 1 - delta x MAD_j)) from day 366 on, ten delta values x two strings per seed, five
seeds. Every method at (a) its published / default calibration and (b) the knob bisected, label-free, on the CLEAN
fleet to eps false-alarm-equivalent openings per unit-year (``bench_core.match_rate``) and then applied unchanged to
the injected fleet. ADT_delta = mean days from the onset to the first alarm day over the detected strings; undetected
within the follow-up counts toward FN (Skomedal's second constraint: FN < 10 % after one year).
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("bench_core.py")
    spec = importlib.util.spec_from_file_location("experiments.bench_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    eps: float = 0.5
    deltas: list[float] = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 50.0]
    per_delta: PositiveInt = 2
    history_days: PositiveInt = 365
    skip: list[str] = ["zhao2019", "fm_deep", "fm_library"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    method: str
    mode: str
    delta: float
    n_strings: int
    n_detected: int
    adt_days: float | None
    fn_rate: float
    seed_adt: list[float | None]


class Result(ExperimentResult):
    protocol: str
    n_units: int
    follow_up_days: int
    clean: dict[str, dict[str, Any]]
    rows: list[Row]


def _inject(c: Any, base_fold: Any, rng: np.random.Generator, config: Config) -> tuple[Any, dict[str, float]]:
    X = base_fold.X.copy()
    v = X["Values"]
    hist = v.iloc[: config.history_days]
    ok = [
        u for u in v.columns if hist[u].notna().sum() >= 200 and v[u].iloc[config.history_days :].notna().mean() > 0.9
    ]
    med = hist.median(axis=1)
    rel = hist.div(med.where(med > 0), axis=0)
    mad = (rel.sub(rel.median())).abs().median()
    picks = rng.choice(ok, size=len(config.deltas) * config.per_delta, replace=False)
    delta_of: dict[str, float] = {}
    for j, u in enumerate(picks):
        d = config.deltas[j // config.per_delta]
        factor = max(0.0, 1.0 - d * float(mad[u]))
        X.loc[X.index[config.history_days :], ("Values", u)] = v[u].iloc[config.history_days :] * factor
        delta_of[str(u)] = d
    fold = c._jam.Fold(base_fold.fleet, "inj", X, base_fold.hist_end, base_fold.episodes, base_fold.lost,
                       base_fold.groups, None, "bench")  # fmt: skip
    return fold, delta_of


def run(config: Config) -> Result:
    c = _core()
    from anomalydetection.datasets import load_pvdaq_9069

    X = load_pvdaq_9069()
    ep = pd.DataFrame({"unit": pd.Series(dtype=str), "cls": pd.Series(dtype=str), "depth": pd.Series(dtype=float),
                       "onset": pd.Series(dtype="datetime64[ns]"),
                       "end": pd.Series(dtype="datetime64[ns]")})  # fmt: skip
    lost = pd.DataFrame(0.0, index=X.index, columns=X["Values"].columns)
    hist_end = X.index[config.history_days]
    base_fold = c._jam.Fold("9069", "adt", X, hist_end, ep, lost, "string", None, "bench")
    bclean = c.Bench("9069o", fold=base_fold)
    ms = [m for m in c.methods() if m.name not in config.skip]
    target = bclean.target_openings(config.eps)
    ops: dict[str, tuple[str, float | None, bool]] = {}
    clean: dict[str, dict[str, Any]] = {}
    for m in ms:
        out = m.nominal(bclean, config.eps)
        mode = "published" if not m.eps_mapped else "nominal"
        ops[f"{m.name}|{mode}"] = (m.name, None, False)
        clean[f"{m.name}|{mode}"] = {"n_open": int(len(out[1])), "open_rate": len(out[1]) / bclean.ctx.unit_years}
    done: set[str] = set()
    for m in ms:
        name = m.group or m.name
        if not m.matched or m.knob is None or name in done:
            continue
        done.add(name)
        lo, hi, inc, lg = m.bracket
        x, _, n_open, ok = c.match_rate(lambda k, m=m: m.knob(bclean, config.eps, k), target, lo, hi, inc, lg)
        ops[f"{name}|matched"] = (m.name, float(x), True)
        clean[f"{name}|matched"] = {"n_open": int(n_open), "ok": bool(ok), "knob": float(x)}
    by_name = {m.name: m for m in ms}
    delays: dict[tuple[str, float], list[list[float | None]]] = {}
    horizon = len(X) - config.history_days
    for seed in config.seeds:
        rng = np.random.default_rng(seed)
        fold, delta_of = _inject(c, base_fold, rng, config)
        binj = c.Bench("9069o", fold=fold)
        for key, (mname, knob, matched) in ops.items():
            m = by_name[mname]
            out = m.knob(binj, config.eps, knob) if matched else m.nominal(binj, config.eps)
            a = out[0]
            for u, d in delta_of.items():
                days = np.flatnonzero(a[u].to_numpy(dtype=bool)) if u in a.columns else np.array([])
                delays.setdefault((key, d), []).append([float(days[0]) if len(days) else None])
    rows = []
    for (key, d), lst in delays.items():
        flat = [v[0] for v in lst]
        det = [v for v in flat if v is not None]
        mname, mode = key.split("|")
        rows.append(Row(method=mname, mode=mode, delta=d, n_strings=len(flat), n_detected=len(det),
                        adt_days=float(np.mean(det)) if det else None, fn_rate=1 - len(det) / len(flat),
                        seed_adt=flat))  # fmt: skip
    return Result(protocol="Skomedal protocol on PVDAQ 9069 (not a reproduction)", n_units=len(X["Values"].columns),
                  follow_up_days=horizon, clean=clean, rows=rows)  # fmt: skip
