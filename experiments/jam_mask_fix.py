# type: ignore
"""Post-hoc correction of the G3 masking scenario (opponent fix F3; pre-stated in research/results/bench_fixes.md).

Same injected scenario and scoring as ``jam_mask`` (PVDAQ 7333, 8 ramps + 8 steps, seeds 0-19), but the point-level
loops (ACI, conformal PID) get a level set by the renewal formula ``alpha_of(eps, n, m)`` (``*_ren``) or n = 1
(``*_n1``) instead of r_star, so that they are not starved by the n-day on-delay. Reference rows: the jam configurations
(``aci_orig``, ``pid_orig``), ``ticket_controller``, the history-calibrated open loop (``open_hist``) and the
null-calibrated open loop at the renewal cut (``open_ren``). eps in a grid that moves the fault load h / eps across 1.

Fault load per seed: ``h_open`` = persistent injected episodes per unit-year, ``h_pt`` = labelled persistent-fault
observed unit-days per unit-year (``n_fault_days`` / unit-years). h / eps is the load in the loop's own unit.
"""

import importlib.util
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from scipy.special import ndtri

from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _load(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleet: str = "7333"
    eps: list[float] = [0.1, 0.5, 2.0, 8.0]
    ctl_key: str
    ctl_stat: str = "daily_z"
    n_ramp: PositiveInt = 8
    n_long: PositiveInt = 8
    depth: tuple[float, float] = (0.05, 0.3)
    ramp_days: tuple[int, int] = (90, 365)
    long_days: tuple[int, int] = (60, 365)
    n_jobs: Annotated[int, Field(ge=1)] = 8


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    seed: int
    eps: float
    method: str
    n_open: int
    n_false: int
    false_rate: float
    total_rate: float
    n_persist: int
    n_persist_detected: int
    recall_persist: float
    share_days_alarm: float
    share_days_alarm_ge5: float
    n_fault_days: int
    h_open: float
    h_pt: float
    n_persist_in_history: int
    level: float | None = None
    """Point-level target / cut level used (None for the controller)."""


class Result(ExperimentResult):
    fleet: str
    unit_years: float
    n_units: int
    rows: list[Row]
    provenance: dict[str, str]


def seed_task(seeds: list[int], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    c = _load("jam_core")
    mk = _load("jam_mask")
    base = c.heldout_fold(cfg["fleet"])
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        fold, loss = mk._inject(c, base, cfg, seed)
        ctx = c.context(fold)
        ccfg = c.cfg_from_key(cfg["ctl_key"])
        n, m = ccfg.n, ccfg.off_delay
        cls = ctx.scored["cls"].to_numpy()
        pers = np.isin(cls, ["ramp", "long"])
        for eps in cfg["eps"]:
            fs = c.scores(fold, cfg["ctl_stat"], eps)
            B = c.budget_of(eps)
            a_nm, ok_nm = c.alpha_of(eps, n, m)
            a_1m, ok_1m = c.alpha_of(eps, 1, m)

            def rec(
                method: str,
                alarms: pd.DataFrame,
                tickets: pd.DataFrame,
                level: float | None,
                seed: int = seed,
                eps: float = eps,
                fold: Any = fold,
                ctx: Any = ctx,
                loss: Any = loss,
                pers: Any = pers,
            ) -> None:
                s = c.score_tickets(tickets, fold, ctx)
                det = np.asarray(s["ttd"])
                share, share5, nd = mk._fault_days(fold, ctx, alarms, loss)
                r = c.rates(s)
                on_hist = int((ctx.scored.loc[pers, "onset"] < fold.hist_end).sum())
                rows.append({"seed": seed, "eps": eps, "method": method, "n_open": s["n_open"], "n_false": s["n_false"],
                             "false_rate": r["false_rate"], "total_rate": r["total_rate"], "n_persist": int(pers.sum()),
                             "n_persist_detected": int((det[pers] >= 0).sum()),
                             "recall_persist": float((det[pers] >= 0).mean()) if pers.any() else float("nan"),
                             "share_days_alarm": share, "share_days_alarm_ge5": share5, "n_fault_days": nd,
                             "h_open": float(pers.sum()) / ctx.unit_years, "h_pt": nd / ctx.unit_years,
                             "n_persist_in_history": on_hist, "level": level})  # fmt: skip

            # jam configurations (reference)
            r = c.online(fold, "aci", eps, cfg["ctl_stat"], ccfg)
            rec("aci_orig", r.alarms, r.tickets[c.TICKET_COLUMNS], c.r_star(eps))
            r = c.online(fold, "conformal_pid", eps, cfg["ctl_stat"], ccfg)
            rec("pid_orig", r.alarms, r.tickets[c.TICKET_COLUMNS], c.r_star(eps))
            res = c.run_controller(fs, eps, ccfg)
            rec("ticket_controller", res.alarms, res.tickets[c.TICKET_COLUMNS], None)
            # renewal-level ACI / PID (n, m of the ticket logic), and n = 1
            for tag, nn, lev in (("ren", n, a_nm), ("n1", 1, a_1m)):
                z = fs.monitor
                r = c.aci(z, B, target=lev, n=nn, off_delay=m)
                rec(f"aci_{tag}", r.alarms, r.tickets[c.TICKET_COLUMNS], lev)
                r = c.conformal_pid(z, B, target=lev, k0=float(-ndtri(lev)), n=nn, off_delay=m)
                rec(f"pid_{tag}", r.alarms, r.tickets[c.TICKET_COLUMNS], lev)
            # open loops: history-calibrated (the controller's warm-start cut) and null-calibrated at the renewal level
            r = c.open_loop(fs.monitor, B, cut="history", warm_history=fs.history, n=n, off_delay=m)
            rec("open_hist", r.alarms, r.tickets[c.TICKET_COLUMNS], r.report.k_end)
            r = c.open_loop(fs.monitor, B, cut=float(-ndtri(a_nm)), n=n, off_delay=m)
            rec("open_ren", r.alarms, r.tickets[c.TICKET_COLUMNS], r.report.k_end)
            _ = (ok_nm, ok_1m)
    return rows


def run(config: Config) -> Result:
    c = _load("jam_core")
    cfg = config.model_dump()
    seeds = list(config.seeds)
    chunks = [seeds[i :: config.n_jobs] for i in range(config.n_jobs)]
    chunks = [ch for ch in chunks if ch]
    done = Parallel(n_jobs=config.n_jobs, verbose=5)(delayed(seed_task)(ch, cfg) for ch in chunks)
    rows = [Row(**r) for batch in done for r in batch]
    base = c.heldout_fold(config.fleet)
    ctx = c.context(base)
    return Result(fleet=config.fleet, unit_years=ctx.unit_years, n_units=len(ctx.units), rows=rows,
                  provenance=_load("jam_eval").provenance())  # fmt: skip
