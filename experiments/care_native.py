"""Our fleet-peer methods under the CARE native protocol (one farm per run; wrappers ``care_native_<farm>.py``).

Protocol (``research/baselines.md`` §2): the farm's event datasets are the cases (A 22, B 15, C 58); the target
turbine of a dataset is monitored over the dataset's prediction part, its history is the dataset's training part
(no other window of the turbine), and the peers are the other turbines of the farm that have data at the same farm
clock time (windows re-aligned by ``datasets._CARE_SHIFT``; farm-C datasets that fit no clock, ``_CARE_OFF_CLOCK``, have
no peers). Everything is a strictly causal forward pass; no status code and no event label reaches a method. Each
method's daily alarm state is mapped to the 10-min prediction steps by ``care.broadcast_daily`` (primary: one-day lag,
causal; sensitivity: same day). ``daily_z_10m`` is the native 10-min statistic (``care.peer_stat_10min``).

A dataset on which the method cannot run (off the clock, no whole monitored day, target without 30 valid history days)
predicts "all normal" and is counted in ``status``. Every configuration is frozen before scoring: the case-study
configurations (``case_main.toml``, selected on the design fleets of ``jam_preregistration.md``) and one target
epsilon ``primary_eps`` fixed here; the other epsilons are reported as a sensitivity, never selected on CARE labels.
The score is ``care.care_score`` (port of EnergyFaultDetector's ``CAREScore``, tested against it).

Run: make experiment EXP=care_native_a (or _b, _c). Summary: experiments/care_summarise.py.
"""

import importlib.util
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import PositiveInt

from anomalydetection.care import (
    STEPS_PER_DAY,
    broadcast_daily,
    care_evaluate_event,
    care_event_fleet,
    care_event_frames,
    care_fleet_frames,
    care_ignore_normal_index,
    care_pack_eval,
    care_unit_name,
    care_windows,
    peer_stat_10min,
)
from anomalydetection.controller import gaussian_cut, open_loop
from anomalydetection.episodes import EPISODE_COLUMNS
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c = _sibling("jam_core")

EPS_FREE = ("leloux_pub", "rule_xy")
EPS_DEPENDENT = ("leloux_gauss", "cosmo", "daily_z", "amr_sb", "amr_fast", "ticket_controller", "daily_z_10m")


class Config(ExperimentConfig):
    farm: Literal["A", "B", "C"]
    eps: list[float] = [0.1, 0.25, 0.5, 1.0]
    """Target false alarms per unit-year of the epsilon-dependent methods (``jam_core.budget_of``)."""
    primary_eps: float = 0.5
    """The single epsilon reported as the headline; fixed before any CARE score was computed."""
    amr_sb: str
    amr_fast: str
    ctl_key: str
    wind_band: tuple[float, float] = (4.0, 12.0)
    min_valid: float = 0.5
    min_steps: PositiveInt = 6
    min_history_days: PositiveInt = 30
    """A target needs this many valid history days to be monitored (``jam_core.context``)."""
    n_days_10m: PositiveInt = 3
    off_delay_days_10m: PositiveInt = 1
    """``daily_z``'s on-delay (3 valid days) and off-delay (1 day) in days, converted to 10-min steps."""


class EventRecord(ExperimentResult):
    """Per event: why / whether our methods ran, and every method's CARE event evaluation."""

    event_id: int
    asset_id: int
    label: str
    status: str
    """ok, off_clock, no_monitored_day, target_not_monitored."""
    n_pred_steps: int
    n_history_days: int
    n_monitored_days: int
    n_evaluable_days: int
    """Monitored days on which the fleet statistic had >= 3 turbines (E12 / E17 rule)."""
    median_peers: float
    evals: dict[str, str]
    """Key ``<method>|eps=<eps or na>|lag=<0 or 1>`` (``daily_z_10m``: ``lag=na``; lag 0 only at the primary eps) to the
    packed ``EventEval`` (``care.care_pack_eval``: ``weighted_score|max_criticality|tp|fp|tn|fn``)."""
    true_share: dict[str, float]
    """Share of prediction steps predicted anomalous, for the primary keys (eps-free or ``primary_eps``)."""


class Result(ExperimentResult):
    farm: str
    n_events: int
    n_ok: int
    events: list[EventRecord]
    zip_sha_note: str


def _record(
    event: Any, preds: dict[str, np.ndarray], farm: Literal["A", "B", "C"], primary: str
) -> tuple[dict[str, str], dict[str, float]]:
    evals, share = {}, {}
    for key, pred in preds.items():
        evals[key] = care_pack_eval(
            care_evaluate_event(
                event.time, pred, event.normal, event.event_start, event.event_end, event.label, event.event_id,
                care_ignore_normal_index(farm),
            )
        )  # fmt: skip
        if "eps=na" in key or f"eps={primary}|" in key:
            share[key] = float(pred.mean())
    return evals, share


def _lags(eps: float, config: Config) -> tuple[Literal[0, 1], ...]:
    return (1, 0) if eps == config.primary_eps else (1,)


def _keys(config: Config) -> list[str]:
    keys = [f"{m}|eps=na|lag={lag}" for m in EPS_FREE for lag in (1, 0)]
    for e in config.eps:
        keys += [f"{m}|eps={e}|lag={lag}" for m in EPS_DEPENDENT if m != "daily_z_10m" for lag in _lags(e, config)]
        keys.append(f"daily_z_10m|eps={e}|lag=na")
    return keys


def _daily_alarms(fold: Any, unit: str, config: Config, cfg: Any, specs: dict[str, Any]) -> dict[str, pd.Series]:
    """Alarm state per monitored day of the target for every daily method (one pass)."""
    ctx = c.context(fold)
    out: dict[str, pd.Series] = {}

    def take(name: str, alarms: pd.DataFrame) -> None:
        out[name] = alarms[unit].astype(bool)

    a, _ = c.native(fold, "leloux_pub", 1.0)
    take("leloux_pub|eps=na", a)
    a = PEER_METHODS["rule_xy"](ctx.hist, ctx.mon, threshold=None, groups=fold.groups, feature="Values")
    take("rule_xy|eps=na", a.reindex(columns=ctx.units).fillna(False))
    for eps in config.eps:
        B = c.budget_of(eps)
        a, _ = c.native(fold, "leloux_gauss", eps)
        take(f"leloux_gauss|eps={eps}", a)
        a, _ = c.native(fold, "cosmo", eps)
        take(f"cosmo|eps={eps}", a)
        fs = c.scores(fold, "daily_z", eps)
        res = open_loop(fs.monitor, B, cut=float(gaussian_cut(B)), n=fs.n, off_delay=fs.off_delay)
        take(f"daily_z|eps={eps}", res.alarms)
        for fam in ("sb", "fast"):
            a, _, _ = c.amr_run(fold, specs[fam], eps)
            take(f"amr_{fam}|eps={eps}", a)
        res = c.run_controller(fs, eps, cfg)
        take(f"ticket_controller|eps={eps}", res.alarms)
    return out


def run(config: Config) -> Result:
    farm = config.farm
    power, wind = care_fleet_frames(farm)
    events = care_windows(farm)
    cfg = c.cfg_from_key(config.ctl_key)
    specs = {"sb": c.amr_from_key(config.amr_sb), "fast": c.amr_from_key(config.amr_fast)}
    keys = _keys(config)
    records: list[EventRecord] = []
    for event in events:
        unit = care_unit_name(farm, event.asset_id)
        steps = event.time
        none = {k: np.zeros(len(steps), dtype=bool) for k in keys}
        status, n_hist, n_mon, n_eval, peers = "ok", 0, 0, 0, float("nan")
        preds = none
        if not event.on_clock:
            status = "off_clock"
        else:
            x, hist_end, last_day = care_event_fleet(
                power, wind, event, config.wind_band, config.min_valid, config.min_steps
            )
            if hist_end > last_day or hist_end not in x.index:
                status = "no_monitored_day"
            else:
                empty = pd.DataFrame(columns=EPISODE_COLUMNS)
                fold = c.Fold(f"care{farm}", str(event.event_id), x, hist_end, empty, pd.DataFrame(), "string")
                ctx = c.context(fold)
                n_hist = int(x.loc[x.index < hist_end, ("Values", unit)].notna().sum())
                mon = x.loc[x.index >= hist_end, "Values"]
                n_mon = len(mon)
                n_eval = int((mon.notna().sum(axis=1) >= 3).sum())
                peers = float(mon.notna().sum(axis=1).median())
                if unit not in ctx.units or n_hist < config.min_history_days:
                    status = "target_not_monitored"
                elif n_eval == 0:
                    status = "no_monitored_day"
                else:
                    preds = dict(none)
                    for key, alarm in _daily_alarms(fold, unit, config, cfg, specs).items():
                        eps_of_key = float("nan") if "eps=na" in key else float(key.rsplit("eps=", 1)[1])
                        for lag in _lags(config.primary_eps if "eps=na" in key else eps_of_key, config):
                            k = f"{key}|lag={lag}"
                            preds[k] = broadcast_daily(alarm, steps + event.shift, lag)  # type: ignore[arg-type]
                    p, w, first = care_event_frames(power, wind, event)
                    z = peer_stat_10min(
                        p, w, first, config.wind_band, STEPS_PER_DAY, config.min_valid, config.min_steps
                    )
                    zt = z.loc[z.index >= first, [unit]]
                    for eps in config.eps:
                        B = c.budget_of(eps)
                        res = open_loop(
                            zt, B, cut=float(gaussian_cut(B)), n=config.n_days_10m * STEPS_PER_DAY,
                            off_delay=config.off_delay_days_10m * STEPS_PER_DAY,
                        )  # fmt: skip
                        a = res.alarms[unit].reindex(steps + event.shift).fillna(False).to_numpy(dtype=bool)
                        preds[f"daily_z_10m|eps={eps}|lag=na"] = a
        evals, share = _record(event, preds, farm, str(config.primary_eps))
        records.append(
            EventRecord(
                event_id=event.event_id, asset_id=event.asset_id, label=event.label, status=status,
                n_pred_steps=len(steps), n_history_days=n_hist, n_monitored_days=n_mon, n_evaluable_days=n_eval,
                median_peers=peers, evals=evals, true_share=share,
            )
        )  # fmt: skip
    return Result(
        farm=farm, n_events=len(records), n_ok=sum(r.status == "ok" for r in records), events=records,
        zip_sha_note="data/external/care_v6/SOURCE.json",
    )  # fmt: skip
