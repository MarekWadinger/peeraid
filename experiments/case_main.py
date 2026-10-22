"""SolarEdge case study, label-free part: every method as a causal forward pass on the author's own PV fleet.

History = the first ``history_days`` data days, monitored = the rest (jpv / jam protocol); frozen configurations of the
pre-registrations (``jam_preregistration.md``); nothing is tuned here. Per method and target epsilon: realised
alarm-opening rate per unit-year, operator load, share on fleet-wide days, string concentration, and the
tickets of module 1.6.7. Shared code: ``case_core.py``. The data are unlabelled: no detection metric exists in
this run (see ``case_inject`` for the injected-fault check). The base detectors are deterministic (KNN): seeds = [0].
"""

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import FilePath, PositiveInt

from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("case_core.py")
    spec = importlib.util.spec_from_file_location("experiments.case_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    data: FilePath
    history_days: PositiveInt = 60
    eps: list[float] = [0.1, 0.25, 0.5, 1.0]
    amr_sb: str
    amr_fast: str
    ctl_key: str
    rq_window: PositiveInt = 30
    classifier: str = "K Nearest Neighbors"
    c0: float = 0.0046
    k: float = 3.0
    refit: PositiveInt = 7
    """Replay refit period (rows) of the weekly 2021 / revised variants (extension, not frozen)."""
    story_module: str = "1.6.7"
    hot_strings: list[str] = ["1.3", "1.5"]
    cluster_min: PositiveInt = 3
    study_first_flag: str = "2021-08-05"
    """Date the 2021 paper reports for the first anomaly of the story module (publications/svk_2021.pdf)."""
    manual_suspicion: str = "2021-09-05"
    """Approximate: the 2021 paper says the module raised suspicion by manual evaluation one month after 5 Aug."""


class Result(ExperimentResult):
    n_modules: int
    n_days: int
    hist_end: str
    first_day: str
    last_day: str
    units: list[str]
    strings: list[str]
    dates: list[str]
    mon_dates: list[str]
    story_residual: list[float | None]
    story_value: list[float]
    story_string_median: list[float]
    story_scores: dict[str, Any]
    fleet_median_energy: list[float]
    fleet_flagged: list[bool]
    frozen: dict[str, str]
    rows: list[dict[str, Any]]


def run(config: Config) -> Result:
    core = _core()
    c = core.c
    fold, yframe = core.real_fold(config.history_days)
    ctx = c.context(fold)
    df = json_to_df(str(config.data))
    flagged = core.fleet_flags(df, config.classifier, config.c0, 42, 3.0)
    flagged.index = fold.X.index
    p = config.model_dump()
    outs = core.run_methods(fold, yframe, p, config.eps, insample=True, extensions=True)
    window = ctx.mon.index
    rows = []
    for o in outs:
        win = df.index if not o.causal else window
        win = fold.X.index if not o.causal else window
        m = core.summarise(o, win, ctx.units, flagged, tuple(config.hot_strings), config.story_module,
                           config.cluster_min)  # fmt: skip
        rows.append({"method": o.method, "group": o.group, "eps": o.eps, "status": o.status, "causal": o.causal,
                     "extension": o.extension,
                     "info": {k: (float(v) if hasattr(v, "item") else v) for k, v in o.info.items()},
                     "metrics": m})  # fmt: skip
    r, _, _ = c._residual_matrix(fold)
    values = fold.X["Values"]
    in_string = [u for u in ctx.units if core.string_of(u) == core.string_of(config.story_module)]
    scores = core.story_scores(yframe, len(ctx.hist), config.story_module, config.classifier, config.c0, config.k)
    return Result(
        n_modules=len(ctx.units), n_days=len(fold.X), hist_end=str(fold.hist_end.date()),
        first_day=str(fold.X.index[0].date()), last_day=str(fold.X.index[-1].date()), units=ctx.units,
        strings=sorted({core.string_of(u) for u in ctx.units}),
        dates=[str(d.date()) for d in fold.X.index], mon_dates=[str(d.date()) for d in window],
        story_residual=[None if pd.isna(v) else float(v) for v in r[config.story_module]],
        story_value=[float(v) for v in values[config.story_module]],
        story_string_median=[float(v) for v in values[in_string].median(axis=1)],
        story_scores=scores,
        fleet_median_energy=[float(v) for v in values.median(axis=1)],
        fleet_flagged=[bool(v) for v in flagged], frozen={"amr_sb": config.amr_sb, "amr_fast": config.amr_fast,
                                                          "ctl": config.ctl_key, "rq_window": str(config.rq_window)},
        rows=rows,
    )  # fmt: skip
