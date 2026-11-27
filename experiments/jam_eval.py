"""Held-out evaluation of the adaptive-model + fixed-rule detector (frozen configs) against the baselines (G1, G2, G6).

One fleet per run (``jam_<fleet>.py`` wrappers + TOML). Frozen configurations come from the pre-registered TOML
(``experiments/jam_preregistration.md``). Protocol: ``jam_core`` docstring. Per epsilon:

- the adaptive detector (each frozen family) at alpha = ``alpha_of(epsilon, n, m)``;
- native static calibrations at their published settings: Leloux 2014 (k = 3 and the Gaussian cut at epsilon), Skomedal
  2021 (10-year rule and the budget replay at epsilon), COSMO (alpha = r*, literal and sqrt(30)-standardised), Farouq
  2022 (own sliding 730 d past and expanding past, level r*), safeband alone (q = 0.99735 and q = 1 - r*);
- alarm-count controllers on the same residual statistic (``daily_z``): ``ticket_controller`` (best design config), ACI,
  conformal PID, Shin 2020, Martinez Gil 2026, Bridges 2017; and the stack ``ticket_controller`` on the adaptive
  model's innovations (extra row);
- matched rows: every knob method's knob bisected, label-free, to the smallest opening count >= the adaptive
  detector's (conservative for the baseline), paired bootstrap of the recall difference (2000, blocked by unit).
"""

import importlib.util
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.settings import Paths


def _core():
    path = Path(__file__).with_name("jam_core.py")
    spec = importlib.util.spec_from_file_location("experiments.jam_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleet: str
    eps: Annotated[list[float], Field(min_length=1)] = [0.1, 0.25, 0.5, 1.0]
    amr_sb: str
    amr_fast: str
    ctl_key: str
    ctl_stat: str = "daily_z"
    rq_window: int = 90
    """Rolling-quantile window (30 / 90 / 365), chosen on design."""
    n_boot: PositiveInt = 2000
    matched: bool = True
    skip: list[str] = []
    """Method names left out (smoke tests only)."""


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_S):
    method: str
    group: str
    """"adaptive", "native", "controller" or "stack"."""
    mode: str
    """"nominal" (published / formula calibration) or "matched:<reference>"."""
    eps: float
    knob: float | None
    info: dict[str, Any]
    metrics: dict[str, Any]
    unit_false: list[int]
    unit_open: list[int]


class Test(_S):
    eps: float
    reference: str
    baseline: str
    recall_ref: float
    recall_base: float
    diff: float
    ci_lo: float
    ci_hi: float
    n_open_ref: int
    n_open_base: int
    reached: bool


class Result(ExperimentResult):
    fleet: str
    hist_end: str
    mon_end: str
    n_units: int
    n_units_total: int
    unit_years: float
    n_episodes: int
    episodes_by_year: dict[str, int]
    frozen: dict[str, str]
    units: list[str]
    unit_years_by_unit: list[float]
    rows: list[Row]
    tests: list[Test]
    provenance: dict[str, str]


def provenance() -> dict[str, str]:
    import subprocess

    out: dict[str, str] = {}
    repo = str(Paths().safeband_repo)
    try:
        out["safeband_commit"] = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                                                text=True, check=True).stdout.strip()  # fmt: skip
        out["safeband_dirty"] = str(bool(subprocess.run(["git", "-C", repo, "status", "--porcelain"],
                                                        capture_output=True, text=True, check=True).stdout.strip()))  # fmt: skip  # noqa: E501
        import river
        import safeband

        out["river_version"] = str(river.__version__)
        out["safeband_import_path"] = str(Path(safeband.__file__).resolve().parent)
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    return out


def get_fold(c: Any, name: str):
    if name.startswith("test_"):  # smoke tests on a design fold, never a held-out fleet
        J = c._jpv.Fold
        return c.jpv_fold(J("p9069", "2019", "2017-01-01", "2019-01-01", "2019-12-31", share=0.08))
    return c.heldout_fold(name)


def matchers(
    c: Any, fold: Any, eps: float, sk: Any, cfg: Any, stat: str, specs: dict, rq_window: int
) -> dict[str, tuple]:
    """name -> (make(knob) -> (alarms, tickets) | ControllerResult, lo, hi, increasing, log)."""
    nat = lambda nm: lambda x: c.native(fold, nm, eps, knob=x, sk=sk)  # noqa: E731
    B = c.budget_of(eps)
    lo_b, hi_b = c.budget_of(1e-3), c.budget_of(100.0)
    out: dict[str, tuple] = {
        "leloux": (nat("leloux_gauss"), 0.3, 8.0, False, False),
        "cosmo": (nat("cosmo"), 0.0, 4.0, False, False),
        "farouq_730": (nat("farouq_730"), 1e-7, 0.5, True, True),
        "farouq_exp": (nat("farouq_exp"), 1e-7, 0.5, True, True),
        "skomedal": (nat("skomedal_eps"), 0.02, 20.0, False, True),
        "safeband": (lambda a: c.native(fold, "safeband_pub", eps, knob=1.0 - a), 1e-9, 0.5, True, True),
        "ticket_controller": (
            lambda b: c.run_controller_budget(fold, stat, eps, cfg, b), lo_b, hi_b, True, True),
    }  # fmt: skip
    for fam, spec in specs.items():
        out[f"rq_{fam}"] = (
            lambda a, spec=spec: c.rq_run(fold, rq_window, eps, spec.n, spec.m, alpha=a)[:2],
            1e-7,
            0.5,
            True,
            True,
        )
    for name in c.ONLINE:
        out[name] = (lambda b, name=name: c.online(fold, name, eps, stat, cfg, target_budget=b), lo_b, hi_b, True, True)
    _ = B
    return out


def run(config: Config) -> Result:
    c = _core()
    fold = get_fold(c, config.fleet)
    ctx = c.context(fold)
    cfg = c.cfg_from_key(config.ctl_key)
    specs = {"sb": c.amr_from_key(config.amr_sb), "fast": c.amr_from_key(config.amr_fast)}
    sk = c.Sk(fold, fold.groups) if "skomedal" not in config.skip else None
    rows: list[Row] = []
    tests: list[Test] = []
    dets: dict[tuple[float, str], np.ndarray] = {}
    opens: dict[tuple[float, str], int] = {}
    scored_units = ctx.scored["unit"].to_numpy()

    def record(method: str, group: str, mode: str, eps: float, alarms: pd.DataFrame, tickets: pd.DataFrame,
               knob: float | None = None, info: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        m = c.score_full(alarms, tickets, fold, ctx)
        o, f, _ = c.per_unit_counts(tickets, fold, ctx)
        rows.append(Row(method=method, group=group, mode=mode, eps=eps, knob=knob, info=info or {}, metrics=m,
                        unit_false=[int(v) for v in f.to_numpy()], unit_open=[int(v) for v in o.to_numpy()]))  # fmt: skip  # noqa: E501
        return m

    for eps in config.eps:
        refs: dict[str, dict[str, Any]] = {}
        for fam, spec in specs.items():
            a, tk, info = c.amr_run(fold, spec, eps)
            m = record(f"amr_{fam}", "adaptive", "nominal", eps, a, tk, info={**info, "spec": spec.key})
            refs[f"amr_{fam}"] = m
            dets[(eps, f"amr_{fam}")] = np.asarray(m["ttd"])
            opens[(eps, f"amr_{fam}")] = m["n_open"]
        # natives at published / formula calibration
        for nm in c.NATIVE:
            if nm in config.skip:
                continue
            a, tk = c.native(fold, nm, eps, sk=sk)
            record(nm, "native", "nominal", eps, a, tk)
        # alarm-count controllers on the statistic
        fs = c.scores(fold, config.ctl_stat, eps)
        res = c.run_controller(fs, eps, cfg)
        ok, hist_rate = c.reachable(fs, eps, cfg)
        record("ticket_controller", "controller", "nominal", eps, res.alarms, res.tickets[c.TICKET_COLUMNS],
               info={"reachable": ok, "hist_rate": hist_rate, "cfg": cfg.key, "k_end": res.report.k_end,
                     "saturated_days": res.report.saturated_days})  # fmt: skip
        for nm in c.ONLINE:
            if nm in config.skip:
                continue
            r = c.online(fold, nm, eps, config.ctl_stat, cfg)
            record(
                nm, "controller", "nominal", eps, r.alarms, r.tickets[c.TICKET_COLUMNS], info={"k_end": r.report.k_end}
            )
        for fam, spec in specs.items():  # rolling empirical quantile with the adaptive detector's rule
            a, tk, info = c.rq_run(fold, config.rq_window, eps, spec.n, spec.m)
            record(f"rq_{fam}", "native", "nominal", eps, a, tk, info={**info, "window": config.rq_window})
        for fam, spec in specs.items():  # stack: the controller on the adaptive model's innovations
            stat = f"amr_{fam}{spec.horizon}"
            fs2 = c.scores(fold, stat, eps)
            r = c.run_controller(fs2, eps, cfg)
            ok2, hr2 = c.reachable(fs2, eps, cfg)
            record(f"stack_{fam}", "stack", "nominal", eps, r.alarms, r.tickets[c.TICKET_COLUMNS],
                   info={"reachable": ok2, "hist_rate": hr2, "k_end": r.report.k_end})  # fmt: skip
        if not config.matched:
            continue
        mt = matchers(c, fold, eps, sk, cfg, config.ctl_stat, specs, config.rq_window)
        for ref_name, ref in refs.items():
            target = int(ref["n_open"])
            for nm, (make, lo, hi, inc, lg) in mt.items():
                if nm in config.skip:
                    continue
                x, r, n_open = c.match_count(make, target, lo, hi, inc, lg)
                alarms, tickets = r if isinstance(r, tuple) else (r.alarms, r.tickets[c.TICKET_COLUMNS])
                m = record(nm, "native" if nm in ("leloux", "cosmo", "farouq_730", "farouq_exp", "skomedal", "safeband", "rq_sb", "rq_fast")  # noqa: E501
                           else "controller", f"matched:{ref_name}", eps, alarms, tickets, knob=float(x),
                           info={"target": target, "reached": bool(n_open >= target)})  # fmt: skip
                if len(scored_units):
                    diff, lo_ci, hi_ci = c.paired_bootstrap(dets[(eps, ref_name)], np.asarray(m["ttd"]),
                                                            scored_units, config.n_boot)  # fmt: skip
                    tests.append(Test(eps=eps, reference=ref_name, baseline=nm, recall_ref=float(ref["recall"]),
                                      recall_base=float(m["recall"]), diff=diff, ci_lo=lo_ci, ci_hi=hi_ci,
                                      n_open_ref=target, n_open_base=int(m["n_open"]), reached=bool(n_open >= target)))  # fmt: skip  # noqa: E501
    ep_year = ctx.scored["onset"].dt.year.value_counts().sort_index()
    return Result(
        fleet=config.fleet, hist_end=str(fold.hist_end.date()), mon_end=str(fold.X.index[-1].date()),
        n_units=len(ctx.units), n_units_total=int(fold.X["Values"].shape[1]), unit_years=ctx.unit_years,
        n_episodes=len(ctx.scored), episodes_by_year={str(k): int(v) for k, v in ep_year.items()},
        frozen={"amr_sb": config.amr_sb, "amr_fast": config.amr_fast, "ctl": config.ctl_key},
        units=ctx.units, unit_years_by_unit=[float(v) for v in (ctx.obs.sum() / c.DAYS_PER_YEAR).to_numpy()],
        rows=rows, tests=tests, provenance=provenance(),
    )  # fmt: skip
