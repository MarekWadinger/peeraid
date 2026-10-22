"""Post-hoc correction run: the jam rolling-quantile baseline (RQ-30) with the corrected validity requirement.

Re-runs ONLY the affected jam cells (rq on the four held-out fleets: nominal at each eps and matched to the adaptive
detector's openings) with ``jam_core.rq_min_valid`` (24 of 30 instead of 30 of 30), next to the stored old rows of
``results/jam_<fleet>`` (read from the committed run files). Also records the share of assessable unit-days.
Labelled post-hoc: see the erratum in ``research/results/jam.md``.
"""

import gzip
import importlib.util
import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from anomalydetection.experiment import ExperimentConfig, ExperimentResult

ROOT = Path(__file__).resolve().parents[1]


def _core():
    path = Path(__file__).with_name("jam_core.py")
    spec = importlib.util.spec_from_file_location("experiments.jam_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleets: Annotated[list[str], Field(min_length=1)]
    eps: list[float] = [0.1, 0.25, 0.5, 1.0]
    amr_fast: str
    rq_window: int = 30


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    fleet: str
    eps: float
    mode: str
    """"nominal" or "matched:amr_fast"."""
    old: dict[str, Any]
    new: dict[str, Any]


class Result(ExperimentResult):
    assessable_share: dict[str, dict[str, float]]
    """Per fleet: share of valid monitored unit-days with a full enough window, old and new requirement."""
    rows: list[Row]


def _old_rows(fleet: str) -> dict[tuple[str, float], dict[str, Any]]:
    run = sorted((ROOT / "results" / f"jam_{fleet}").glob("*"))[-1]
    p = run / "result.json.gz"
    if p.exists():
        with gzip.open(p, "rt") as fh:
            d = json.loads(fh.read())
    else:
        d = json.loads((run / "result.json").read_text())
    return {(r["mode"], r["eps"]): r["metrics"] for r in d["rows"] if r["method"] == "rq_fast"}


def _summ(m: dict[str, Any], eps: float) -> dict[str, Any]:
    uy = m["unit_years"]
    return {"n_open": m["n_open"], "false_rate_exempt": m["n_false_exempt"] / uy,
            "ratio": m["n_false_exempt"] / uy / eps, "recall": m["recall"], "precision": m.get("precision"),
            "n_detected": m["n_detected"], "n_episodes": m["n_episodes"]}  # fmt: skip


def run(config: Config) -> Result:
    c = _core()
    rows: list[Row] = []
    share: dict[str, dict[str, float]] = {}
    spec = c.amr_from_key(config.amr_fast)
    for fl in config.fleets:
        fold = c.heldout_fold(fl)
        ctx = c.context(fold)
        old = _old_rows(fl)
        r, H, _ = c._residual_matrix(fold)
        _, nv = c.rq_counts(fold, config.rq_window)
        valid = ~np.isnan(r.to_numpy(float))[H:]
        need = c.rq_min_valid(config.rq_window)
        share[fl] = {"old": float(((nv[H:] >= c.RQ_MIN_VALID) & valid).sum() / valid.sum()),
                     "new": float(((nv[H:] >= need) & valid).sum() / valid.sum())}  # fmt: skip
        for eps in config.eps:
            a, tk, _ = c.rq_run(fold, config.rq_window, eps, spec.n, spec.m)
            m = c.score_full(a, tk, fold, ctx)
            rows.append(
                Row(fleet=fl, eps=eps, mode="nominal", old=_summ(old[("nominal", eps)], eps), new=_summ(m, eps))
            )
            a0, t0, _ = c.amr_run(fold, spec, eps)
            target = len(t0[(t0["open"] >= fold.hist_end) & t0["unit"].isin(ctx.units)])

            def make(al: float, fold=fold, eps=eps):
                return c.rq_run(fold, config.rq_window, eps, spec.n, spec.m, alpha=al)[:2]

            x, res, n_open = c.match_count(make, target, 1e-7, 0.5, True, True)
            m2 = c.score_full(res[0], res[1], fold, ctx)
            rows.append(Row(fleet=fl, eps=eps, mode="matched:amr_fast",
                            old=_summ(old[("matched:amr_fast", eps)], eps),
                            new={**_summ(m2, eps), "target": target, "reached": bool(n_open >= target)}))  # fmt: skip
    return Result(assessable_share=share, rows=rows)
