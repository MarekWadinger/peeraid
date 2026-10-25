# type: ignore
# ruff: noqa: E501
"""Withheld validation on Hill of Towie 2025 (``experiments/withheld_hot2025_preregistration.md``).

One run, option A frozen (outage type on the rolling 90-day baseline, persistent type on the frozen one,
``clip_quantile=None``, ``off_delay=1``, window 90, D_big 0.5, D_small 0.05, n 7). History = the previous calendar year
(2024, seen data, used only as warm-up and history, never scored), scored = the calendar year after it (2025, withheld).
Labels: ``hill_of_towie_fault_labels`` unchanged. Competitors at published settings (``rule_xy``, ``peers_leloux``, the
2021 method run forward); our outage cut D_big is matched to each competitor's exempt false-alarm count by the same log
bisection as ``types_wind`` (bracket 0.06..1.5, D_small stays 0.05). Reuses the ``types_wind`` / ``simple_bench``
harness unchanged; this file only builds the one-year fold and calls it.

The same file serves the plumbing check on seen data (``withheld_hot2025_dry``: history 2023, scored 2024). The bootstrap,
the verdicts and the tables are in ``withheld_hot2025_summarise.py``.
"""

import importlib.util
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.datasets import EXTERNAL_DIR, hill_of_towie_fault_labels
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

_d = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", _d / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tw = _load("types_wind")
_core = _load("option_b_core")
_sb, _w6, tc = _tw._sb, _tw._w6, _tw.tc
Row = _sb.Row


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    """Sub-directory of ``data/external`` holding the history year ("" = ``data/external`` itself)."""
    scored_root: str = "heldout_hot_2025"
    """Sub-directory of ``data/external`` holding the scored year (the sealed directory)."""
    competitors: list[str] = ["rule_xy", "peers_leloux", "v2021"]
    # option A, spelled out (all equal to the library defaults except the two baselines)
    outage_baseline: str = "rolling"
    persistent_baseline: str = "frozen"
    clip_quantile: float | None = None
    off_delay: int = 1
    window: int = 90
    d_big: float = 0.5
    d_small: float = 0.05
    n: int = 7


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Episode(_S):
    unit: str
    onset: str
    end: str
    days: int


class Result(ExperimentResult):
    history_year: int
    scored_year: int
    hist_end: str
    last_day: str
    n_units: int
    units: list[str]
    unit_years: float
    n_episodes: int
    scored_episodes: list[Episode]
    months: list[str]
    cell_years: list[list[float]]
    share_missing_scored_unit_days: float
    n_outage_open: int
    n_persistent_open: int
    outage: Row
    persistent: Row
    competitors: list[Row]
    matched: list[Row]
    seconds: float


def _roots(config: Config) -> list[tuple[list[int], Path]]:
    h, s = config.history_root, config.scored_root
    if h == s:
        return [([config.history_year, config.scored_year], EXTERNAL_DIR / h)]
    return [([config.history_year], EXTERNAL_DIR / h), ([config.scored_year], EXTERNAL_DIR / s)]


def build_fold(c, config: Config):
    """Two-year fold: history = ``history_year``, monitored = ``scored_year``; exempt stops from each data root."""
    jr, jam = c._jreal, c._jam
    parts = _roots(config)
    rl = hill_of_towie_fault_labels(
        years=[config.history_year, config.scored_year], roots=list(dict.fromkeys(r for _, r in parts))
    )
    X = rl.X
    cols = X["Values"].columns
    ex = None
    for years, root in parts:
        part = jr.hot_exempt(years, root, X.index, cols)
        ex = part if ex is None else (ex | part)
    hist_end = pd.Timestamp(f"{config.scored_year}-01-01")
    return jam._slice("hot", "withheld", X, rl.episodes, rl.lost_energy, hist_end, X.index[-1], "string", ex, "v6")


def run(config: Config) -> Result:
    t0 = time.time()
    # option A is hard-wired by ``option_b_core.patched`` ("optA"); refuse a config that says otherwise
    if (config.outage_baseline, config.persistent_baseline, config.clip_quantile, config.off_delay) != (
        "rolling",
        "frozen",
        None,
        1,
    ):
        raise ValueError("only option A (rolling outage, frozen persistent, no gate, off_delay 1) is frozen")
    if (config.window, config.d_big, config.d_small, config.n) != (90, 0.5, 0.05, 7):
        raise ValueError("window, d_big, d_small and n are frozen at the library defaults")
    _tw._unit_alarm_episodes = _core.patched(_tw._unit_alarm_episodes, config.clip_quantile, config.off_delay)
    _tw.BASELINE = "optA"
    sc = _sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=build_fold(c, config))
    units, hist_end = b.ctx.units, b.fold.hist_end

    ep = _tw._uae(b.ctx.hist, b.ctx.mon, groups="string")
    ep = ep[ep["unit"].isin(units)]
    mon = ep[ep["open"] >= hist_end]

    def metrics_of(kind: str, mode: str, params: dict) -> Row:
        frame = tc.alarm_frame(ep[ep["type"] == kind], b.ctx.mon.index, units)
        met, tk, es = _sb._metrics(c, sc, b, c._alarm_out(c._units(b, frame)), None)
        return Row(method=f"{kind}_type", mode=mode, eps=None, knob=None, params=params, metrics=met, ok=None,
                   tickets=tk, episodes=es)  # fmt: skip

    outage = metrics_of("outage", "published", {"d_big": config.d_big, "window": float(config.window)})
    persistent = metrics_of("persistent", "published", {"d_small": config.d_small, "n": float(config.n)})

    methods = {m.name: m for m in c.methods()}
    v21 = _w6.v6.v2021_alarms(b.fold.X["Values"], b.n_hist, units).reindex(columns=units)
    comp_rows = []
    for name in config.competitors:
        out = c._alarm_out(c._units(b, v21)) if name == "v2021" else methods[name].nominal(b, c.PRIMARY_EPS)
        met, tk, es = _sb._metrics(c, sc, b, out, None)
        comp_rows.append(Row(method=name, mode="published", eps=None, knob=None, params={}, metrics=met, ok=None,
                             tickets=tk, episodes=es))  # fmt: skip
    matched = _tw._matched(c, sc, b, config.competitors)

    sc_ep = b.ctx.scored
    episodes = [
        Episode(unit=u, onset=str(o.date()), end=str(e.date()), days=int((e - o).days) + 1)
        for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False)
    ]
    mon_vals = b.ctx.mon["Values"][units]
    return Result(
        history_year=config.history_year, scored_year=config.scored_year, hist_end=str(hist_end.date()),
        last_day=str(b.fold.X.index[-1].date()), n_units=len(units), units=list(units),
        unit_years=float(b.ctx.unit_years), n_episodes=len(sc_ep), scored_episodes=episodes,
        months=list(b.ctx.months), cell_years=sc.cell_years(b),
        share_missing_scored_unit_days=float(mon_vals.isna().to_numpy().mean()),
        n_outage_open=int((mon["type"] == "outage").sum()), n_persistent_open=int((mon["type"] == "persistent").sum()),
        outage=outage, persistent=persistent, competitors=comp_rows, matched=matched, seconds=time.time() - t0,
    )  # fmt: skip
