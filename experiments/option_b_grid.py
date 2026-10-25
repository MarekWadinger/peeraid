# type: ignore
"""Option-B tuning grid on the seen wind fleets (``option_b_prestatement.md``): outage type, published setting.

Per grid point (q, m) and per reference point (frozen, option A): false outage alarms (exempt convention) per fleet and
per turbine-year, detected episodes, and the share of false openings that re-open within 7 days of the same turbine's
previous outage close. Fleets: Hill of Towie 2016-2024, Penmanshiel, Kelmarsh (Hill of Towie 2025 / 2026 are not
loaded). EXPLORATORY: tuning and reporting use the same seen data.
"""

import itertools
import time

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


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")
REOPEN_DAYS = 7


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    quantiles: list[float] = [0.8, 0.9, 0.95]
    delays: list[int] = [2, 3, 5, 7]


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str
    q: float | None
    m: int
    fleet: str
    unit_years: float
    n_episodes: int
    n_detected: int
    n_open: int
    n_false_exempt: int
    false_per_unit_year: float
    n_false_exempt_reopen7: int
    n_gated_unit_days: int


class Result(ExperimentResult):
    points: list[Point]
    seconds: float


def _variants(config: Config):
    yield "frozen", None, 1, {"baseline": "frozen"}
    yield "optA", None, 1, {"outage_baseline": "rolling", "persistent_baseline": "frozen"}
    for q, m in itertools.product(config.quantiles, config.delays):
        yield f"B_q{q}_m{m}", q, m, {"baseline": "frozen", "clip_quantile": q, "off_delay": m}


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    pts = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units, hist_end = b.ctx.units, b.fold.hist_end
        for variant, q, m, kw in _variants(config):
            ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, groups="string", **kw)
            ep = ep[ep["unit"].isin(units)]
            frame = tc.alarm_frame(ep[ep["type"] == "outage"], b.ctx.mon.index, units)
            out = c._alarm_out(c._units(b, frame))
            met, _, _ = _sb._metrics(c, sc, b, out, None)
            tk = out[1]
            tk = tk[tk["unit"].isin(units)].sort_values(["unit", "open"]).reset_index(drop=True)
            tk["gap"] = (tk["open"] - tk.groupby("unit")["close"].shift(1)).dt.days
            mon = tk[(tk["open"] >= hist_end) & (tk["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
            fl = sc.ticket_flags(c, b, tk)
            reopen = int((fl["false_ex"].to_numpy() & (mon["gap"].to_numpy() <= REOPEN_DAYS)).sum())
            gated = 0
            if q is not None:
                from anomalydetection.alarm_types import _near_rated

                gated = int(_near_rated(b.ctx.hist, b.ctx.mon, "Values", "string", q)[len(b.ctx.hist) :].sum())
            pts.append(Point(variant=variant, q=q, m=m, fleet=name, unit_years=float(met["unit_years"]),
                             n_episodes=int(met["n_episodes"]), n_detected=int(met["n_detected"]),
                             n_open=int(met["n_open"]), n_false_exempt=int(met["n_false_exempt"]),
                             false_per_unit_year=float(met["false_rate_exempt"]),
                             n_false_exempt_reopen7=reopen, n_gated_unit_days=gated))  # fmt: skip
    return Result(points=pts, seconds=time.time() - t0)
