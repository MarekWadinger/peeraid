"""G3 masking scenario: persistent steps and ramps injected into PVDAQ 7333 (bar v4).

Per seed ``episodes.inject_stress_episodes`` puts ``n_ramp`` ramps (90-365 d, final loss 5-30 %, persisting to the
end of the data) and ``n_long`` constant steps (60-365 d, loss 5-30 %) on disjoint random units of the real fleet
(its real outages stay in X and in the label set; no seasonal pattern).

Scored per seed at the primary epsilon: the frozen adaptive detectors at their formula alpha; every knob baseline
matched, label-free, to the smallest opening count >= the adaptive detector's; the alarm-count controllers.

Metrics: share of persistent-fault days (labelled days of injected ramps and steps, monitored window, observed
unit-days) under an open alarm (all labelled days, and days with loss >= 5 %); recall of the injected episodes
(ramp + long); realised event-level false-alarm rate. Real outages are labelled episodes but not part of the
persistent-fault metrics.
"""

import importlib.util
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from anomalydetection.episodes import EPISODE_COLUMNS, inject_stress_episodes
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
    eps: float = 0.5
    amr_sb: str
    amr_fast: str
    ctl_key: str
    ctl_stat: str = "daily_z"
    rq_window: int = 90
    n_ramp: PositiveInt = 8
    n_long: PositiveInt = 8
    depth: tuple[float, float] = (0.05, 0.3)
    ramp_days: tuple[int, int] = (90, 365)
    long_days: tuple[int, int] = (60, 365)
    methods: list[str] = [
        "leloux", "cosmo", "farouq_730", "farouq_exp", "skomedal", "safeband", "rq_sb", "rq_fast",
        "ticket_controller", "aci", "conformal_pid", "shin_cfar", "bridges_threshold",
    ]  # fmt: skip
    n_jobs: Annotated[int, Field(ge=1)] = 8


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    seed: int
    method: str
    group: str
    matched_to: str | None
    n_open: int
    n_false: int
    false_rate: float
    total_rate: float
    n_persist: int
    n_persist_detected: int
    recall_persist: float
    n_ramp: int
    n_ramp_detected: int
    n_long: int
    n_long_detected: int
    share_days_alarm: float
    share_days_alarm_ge5: float
    n_fault_days: int
    k_end: float | None = None


class Result(ExperimentResult):
    fleet: str
    eps: float
    n_units: int
    unit_years: float
    rows: list[Row]
    provenance: dict[str, str]


def _inject(c: Any, base: Any, cfg: dict[str, Any], seed: int):
    ef = inject_stress_episodes(
        base.X, n_ramp=cfg["n_ramp"], ramp_days=tuple(cfg["ramp_days"]), ramp_depth=tuple(cfg["depth"]),
        n_long=cfg["n_long"], long_days=tuple(cfg["long_days"]), long_depth=tuple(cfg["depth"]), n_seasonal=0,
        seed=seed,
    )  # fmt: skip
    inj = ef.episodes[EPISODE_COLUMNS]
    real = base.episodes[EPISODE_COLUMNS]
    # a unit may carry a real outage and an injected episode: the label windows only decide true / false
    episodes = pd.concat([real.assign(cls="outage"), inj], ignore_index=True)
    fold = c.Fold(base.fleet, f"mask_s{seed}", ef.X, base.hist_end, episodes,
                  pd.DataFrame(0.0, index=ef.X.index, columns=ef.X["Values"].columns), base.groups, None, "heldout")  # fmt: skip  # noqa: E501
    loss = (ef.lost_energy / ef.X_clean["Values"].where(ef.X_clean["Values"] > 0)).fillna(0.0)
    return fold, loss


def _fault_days(fold: Any, ctx: Any, alarms_mon: pd.DataFrame, loss: pd.DataFrame) -> tuple[float, float, int]:
    """Share of labelled persistent-fault unit-days (monitored window, observed) with an open alarm."""
    sc = ctx.scored[ctx.scored["cls"].isin(["ramp", "long"])]
    hit = hit5 = n = n5 = 0
    for unit, on, en in sc[["unit", "onset", "end"]].itertuples(index=False):
        idx = alarms_mon.index[(alarms_mon.index >= on) & (alarms_mon.index <= en)]
        obs = ctx.obs.loc[idx, unit].to_numpy()
        a = alarms_mon.loc[idx, unit].to_numpy()[obs]
        l5 = (loss.loc[idx, unit].to_numpy() >= 0.05)[obs]
        n += len(a)
        hit += int(a.sum())
        n5 += int(l5.sum())
        hit5 += int((a & l5).sum())
    return (hit / n if n else float("nan")), (hit5 / n5 if n5 else float("nan")), n


def seed_task(seeds: list[int], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    c = _load("jam_core")
    ev = _load("jam_eval")
    base = c.heldout_fold(cfg["fleet"])
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        fold, loss = _inject(c, base, cfg, seed)
        ctx = c.context(fold)
        eps = cfg["eps"]
        ccfg = c.cfg_from_key(cfg["ctl_key"])
        specs = {"sb": c.amr_from_key(cfg["amr_sb"]), "fast": c.amr_from_key(cfg["amr_fast"])}
        sk = c.Sk(fold, fold.groups) if "skomedal" in cfg["methods"] else None

        def rec(method: str, group: str, matched: str | None, alarms: pd.DataFrame, tickets: pd.DataFrame,
                k_end: float | None = None, seed: int = seed, fold: Any = fold, ctx: Any = ctx, loss: Any = loss) -> int:  # fmt: skip  # noqa: E501
            s = c.score_tickets(tickets, fold, ctx)
            det = np.asarray(s["ttd"])
            cls = ctx.scored["cls"].to_numpy()
            pers = np.isin(cls, ["ramp", "long"])
            share, share5, nd = _fault_days(fold, ctx, alarms, loss)
            r = c.rates(s)
            rows.append({"seed": seed, "method": method, "group": group, "matched_to": matched, "n_open": s["n_open"],
                         "n_false": s["n_false"], "false_rate": r["false_rate"], "total_rate": r["total_rate"],
                         "n_persist": int(pers.sum()), "n_persist_detected": int((det[pers] >= 0).sum()),
                         "recall_persist": float((det[pers] >= 0).mean()) if pers.any() else float("nan"),
                         "n_ramp": int((cls == "ramp").sum()), "n_ramp_detected": int((det[cls == "ramp"] >= 0).sum()),
                         "n_long": int((cls == "long").sum()), "n_long_detected": int((det[cls == "long"] >= 0).sum()),
                         "share_days_alarm": share, "share_days_alarm_ge5": share5, "n_fault_days": nd,
                         "k_end": k_end})  # fmt: skip
            return s["n_open"]

        targets: dict[str, int] = {}
        for fam, spec in specs.items():
            a, tk, _ = c.amr_run(fold, spec, eps)
            targets[f"amr_{fam}"] = rec(f"amr_{fam}", "adaptive", None, a, tk)
        mt = ev.matchers(c, fold, eps, sk, ccfg, cfg["ctl_stat"], specs, cfg["rq_window"])
        for ref, target in targets.items():
            for nm in cfg["methods"]:
                make, lo, hi, inc, lg = mt[nm]
                _, r, n_open = c.match_count(make, target, lo, hi, inc, lg)
                alarms, tickets = r if isinstance(r, tuple) else (r.alarms, r.tickets[c.TICKET_COLUMNS])
                grp = "controller" if nm in c.ONLINE or nm == "ticket_controller" else "native"
                rec(nm, grp, ref, alarms, tickets)
        # nominal rows of the controllers (their own target epsilon)
        fs = c.scores(fold, cfg["ctl_stat"], eps)
        res = c.run_controller(fs, eps, ccfg)
        rec("ticket_controller", "controller", None, res.alarms, res.tickets[c.TICKET_COLUMNS], res.report.k_end)
        for nm in ("aci", "conformal_pid"):
            r = c.online(fold, nm, eps, cfg["ctl_stat"], ccfg)
            rec(nm, "controller", None, r.alarms, r.tickets[c.TICKET_COLUMNS], r.report.k_end)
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
    return Result(fleet=config.fleet, eps=config.eps, n_units=len(ctx.units), unit_years=ctx.unit_years, rows=rows,
                  provenance=_load("jam_eval").provenance())  # fmt: skip
