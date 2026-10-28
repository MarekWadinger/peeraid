"""E12 held-out evaluation of ``peer.conformal_peer``; protocol in experiments/e12_preregistration.md (binding).

Shared code of the E12 runs; one fleet per run (thin wrappers ``e12_<fleet>.py`` + ``.toml``):
``make experiment EXP=e12_syn_h0`` / ``e12_syn_h05`` (H1), ``e12_care_b`` / ``e12_care_c`` (H3), ``e12_se`` (D,
design data). Summary, GC1-GC3 and figures: ``uv run python experiments/e12_summarise.py``.

A fleet is one config entry (``Config.fleet``, discriminated by ``kind``): "synthetic" (H1), "pv_injected" (D),
"pvdaq" (H2), "care" (H3), "hill_of_towie" (H4). Runs: also ``e12_pvdaq9069_inj`` (H2, primary held-out injected PV
fleet), ``e12_pvdaq_inj`` (H2a, system 2107), ``e12_pvdaq_silver`` (H2b),
``e12_hot_down`` (H4a), ``e12_hot_t13`` (H4b). Per fleet and seed:

1. Build the fleet. H1: ``make_synthetic_episodes`` plus the seasonal noise growth (``_noise_ramp``): each unit's
   relative deviation from its noise-free signal is multiplied by a_t = growth^(t / (T - 1)) (geometric, 1 -> 20 over
   the 365 days), the deficit episodes are re-applied to the new clean copy, labels unchanged. D: ``inject_pv_episodes``
   on SolarEdge. H3: ``datasets.care_peer_fleet`` (daily production proxy) with (a) its anomaly events and (b)
   status-downtime episodes from ``load_care(label="status")`` (zip read in place): maximal runs of >= 1 calendar day
   with >= 50 % of the day's 144 10-min steps in abnormal status. CARE days with fewer than 3 turbines with a proxy
   are set to NaN for every turbine (no peer reference; the 3-peer rule of ``care_peer_fleet``'s depth).
   H2 (PVDAQ 9069, ``load_pvdaq_9069``, 239 string channels in 20 combiner peer groups, daily Ah, 2019-2020, the
   primary held-out PV fleet; and PVDAQ 2107, ``load_pvdaq_2107``, 24 inverters, 2024-2025, one peer group; both
   with real unlabelled events): a fixed label-free rule (``_pvdaq_events``) finds the real events, with the
   reference = the unit's peer-group median (the fleet median for 2107's single group): zero-energy days (< 1 % of
   the peer median while it is > 0) and runs of >= 14 valid days with ratio-to-peer-median < 0.8 x the unit's own
   median ratio (over
   the whole period; NaN days neither flag nor break a run); episodes = maximal runs of such days ("outage" if all
   zero-energy, else "partial"). (a) "injected" (pre-registered H2): those unit-days are set to NaN, then
   ``inject_pv_episodes`` (Values only; lost energy 0 on NaN days). (b) "silver" (addition, not pre-registered):
   the real events themselves are the labels, no injection; they are derived from the same peer ratio the
   detectors see (circular for the partial class; outages are objective). H4 (Hill of Towie, ``load_hill_of_towie``,
   21 turbines, 2020-2024): (a) "downtime": the dataset's downtime episodes (fault, commanded, unavailable,
   environment, grid) on feature "Energy" (daily kWh, downtime included), groups = fleet; (b) "t13_gain": T13's
   AeroUp (2021-09-23), the only single-unit upgrade, on feature 1 / "Values" (a gain becomes a deficit), data cut
   the day before the next turbine's AeroUp (2022 rollout), label = T13 from its onset to the cut (anecdotal).
2. Split (``Config.split``). "fleet": history = the fleet's first ``burn_in`` (60) valid days (days with >= 3 units
   observed), monitoring = the rest, one split for all units; on synthetic and SolarEdge every day is valid, so this
   is the first 60 days (as E11); used for H1, H2, H4, D. "unit": history = each unit's first 60 valid days. On CARE
   the turbines' spans are staggered (farm B: median 2 turbines with data per day), so a unit enters monitoring after
   its own 60th valid day; each entry cohort is run with X_history = all fleet days before its entry (forced
   deviation from "first 60 days of each fleet": a single fleet-wide split leaves the late turbines without history,
   and every history-based detector then never alarms on them). Units with fewer than 61 valid days are not
   monitored. No recalibration.
3. Methods (``Config.detectors``) at their label-free default: conformal_peer with alpha = B / (100 DAYS_PER_MONTH)
   and the resolution rule W = max(30, ceil(2 * 100 * DAYS_PER_MONTH / (B N))), N = number of units in the fleet
   frame (the conformal pool is all units: ``conformal_peer`` pools every unit whatever ``groups`` is);
   fleet_cusum fleet-calibrated (``calibrate_threshold(trim="fleet")`` on the history, budget B); rule_xy,
   peers_leloux, cusum_pooled, shewhart_ms at their published defaults (budget-free; stored once, budget None).
   Where a clean copy exists (synthetic, injected): every method at its ``peer.matched_threshold`` on the clean copy
   (conformal with W(B), bisected from alpha <= 0.1: ``CONFORMAL_MATCH_FLOOR``). On real-label fleets: rule_xy at
   the label-free equal rate (GC3): x bisected
   (``matched_threshold`` on the real monitoring data) so that rule_xy's ticket rate (all tickets, no labels) is <=
   conformal's ticket rate at B, the smallest such x.
4. Score (``episodes.ticket_metrics``, lag 2 d, grace 2 d) per entry cohort with monitor_start = the cohort's entry
   and exposure = observed unit-days after entry; counts are summed over cohorts. Per scored episode (onset on or
   after the unit's entry) the single-episode ``ticket_metrics`` gives TTD and the recovered share. A per-ticket
   recount (open day in [onset, end + grace] of an episode of the unit = true) must equal ``n_false``; it also gives
   false tickets by calendar month and the CARE "union" sensitivity (false = outside both label sets; not
   pre-registered). On CARE every ticket outside the labelled episodes counts as false, which over-counts real
   unlabelled events (pre-registration).

Stored (columnar, exact counts, so every summary number is rebuilt from result.json): scored episodes with lost
energy; per (labels, seed) exposure and months; per run threshold, ticket counts, false ticket-days, EWR, per-episode
TTD and recovered share, false tickets by month, clean-copy ticket count (matched), the conformal pool diagnostic
(median trailing-window pool size and the implied smallest attainable rate), the equal-rate target.

The p-value. Runs use ``conformal_peer`` after the library fix "count the tested value once in the conformal peer
p-value" (p = #{pool <= T} / |pool|, smallest p = 1 / |pool|). The pre-registered method is run with this corrected
p-value; the earlier code counted the tested value twice (smallest p = 2 / (|pool| + 1)), which this script's smoke runs
had also exposed. Ablation (role "ablation", not pre-registered, never the headline, never counted for GC1-GC3):
``conformal_peer_restd`` = conformal_peer with ``restandardise=True`` (daily cross-sectional median / MAD scaling).

GO criteria, evaluated by e12_summarise.py exactly as follows (fixed before the committed runs; the vacuous-cell rules
were written after smoke runs with the old p-value showed conformal raising no ticket on CARE B; disclosed as such):

- GC1. Held-out cells: every synthetic / injected fleet with role "held_out" (labels "injected") and every real
  fleet x label set in {event, status}. Statistic of a cell at budget B: synthetic/injected = median over seeds of
  the false-ticket rate per 100 unit-months; real = pooled count / exposure (single realisation) with an exact
  Poisson 95 % interval. B_min = 2, the smallest grid budget (the resolution rule makes every grid budget attainable
  with a full pool; data gaps only coarsen p and lower the rate; the realised pool is reported). Part (i):
  conformal_peer's statistic <= 1.5 B in every held-out cell at every B in {2, 5, 10}. Part (ii): at least one of
  rule_xy default, peers_leloux default, fleet_cusum fleet-calibrated has statistic >= 2 B in at least one held-out
  cell at at least one grid B. GO = (i) and (ii). The union label set is a sensitivity only. A cell where conformal
  raises no ticket and its smallest attainable alpha (``min_rate``) exceeds B passes (i) only vacuously; it is
  reported as "vacuous", and GC1 is stated both literally and with vacuous cells counted as not passing.
- GC2. Held-out synthetic / injected fleets, every B: d_s = EWR(conformal_peer matched) - EWR(rule_xy matched) per
  seed; 95 % percentile bootstrap interval of mean d over seeds (10 000 resamples, numpy default_rng(0)). A cell
  passes if the upper end is >= 0. GO = every held-out fleet x B passes. The design fleet D is reported, not counted.
- GC3. CARE farms B and C, status-downtime labels, every B: the comparison is at equal rate if rule_xy's realised
  false-ticket rate is within +-25 % of conformal's (|FT_rule / FT_conf - 1| <= 0.25; both 0 counts as equal). A
  cell passes if it is at equal rate and conformal's episode recall >= rule_xy's. A cell not at equal rate does not
  pass (reported as such). A cell where conformal raises no ticket has no rate to match: "not evaluable", does not
  pass. GO = every farm x B passes. Event labels: reported, not counted.
"""

import math
from collections.abc import Callable
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FilePath, PositiveFloat, PositiveInt, model_validator

from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.datasets import (
    CARE_PEER_SENSORS,
    care_peer_fleet,
    load_care,
    load_hill_of_towie,
    load_pvdaq_2107,
    load_pvdaq_9069,
)
from anomalydetection.episodes import (
    DAYS_PER_MONTH,
    EPISODE_COLUMNS,
    EpisodeFleet,
    inject_pv_episodes,
    make_synthetic_episodes,
    ticket_metrics,
    tickets_from_alarms,
)
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import PEER_METHODS, calibrate_threshold, matched_threshold, peer_residuals, ticket_rate

CARE_STEPS_PER_DAY = 144
"""10-min steps per day in CARE to Compare."""

CONFORMAL_MATCH_FLOOR = 1.0
"""Smallest -log10(alpha) of conformal_peer's matched bisection (alpha <= 0.1). ``matched_threshold`` starts at 0
(alpha = 1): every day alarms, so each unit holds one ticket that never closes, and on a fleet with
N / unit-months <= B that degenerate state already meets the budget and is returned (seen on the H1 smoke run,
seed 0, B = 10). The ticket rate is not monotone near alpha = 1; above alpha = 0.1 it is."""


# ─── Config ───────────────────────────────────────────────────────────────────


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticFleet(_Strict):
    """H1: ``make_synthetic_episodes`` with a geometric noise ramp (``noise_growth`` x over the period)."""

    kind: Literal["synthetic"] = "synthetic"
    name: str
    role: Literal["held_out", "design"] = "held_out"
    n_units: Annotated[int, Field(ge=2)] = 100
    n_steps: Annotated[int, Field(ge=90)] = 365
    faulty_share: Annotated[float, Field(ge=0, le=0.5)] = 0.04
    depths: Annotated[list[PositiveFloat], Field(min_length=1)] = [1.0, 2.0, 3.0, 5.0]
    heterogeneity: Annotated[float, Field(ge=0)] = 0.0
    noise: Annotated[float, Field(gt=0, le=0.5)] = 0.05
    rho: Annotated[float, Field(ge=0, lt=1)] = 0.5
    df: Annotated[float, Field(gt=2)] | None = 4.0
    noise_growth: Annotated[float, Field(ge=1)] = 20.0


class InjectedPVFleet(_Strict):
    """D (SolarEdge, design) and later H2 (PVDAQ): ``inject_pv_episodes`` on a real PV fleet."""

    kind: Literal["pv_injected"] = "pv_injected"
    name: str
    role: Literal["held_out", "design"]
    source: Literal["solaredge"]
    data: FilePath
    faulty_share: Annotated[float, Field(ge=0, le=0.5)] = 0.04


class CareFleet(_Strict):
    """H3: one CARE to Compare farm with real labels (single realisation)."""

    kind: Literal["care"] = "care"
    name: str
    role: Literal["held_out", "design"] = "held_out"
    farm: Literal["A", "B", "C"]
    labels: Annotated[list[Literal["event", "status"]], Field(min_length=1)] = ["event", "status"]
    down_share: Annotated[float, Field(gt=0, le=1)] = 0.5
    min_peers: PositiveInt = 3
    union_sensitivity: bool = True


class PvdaqFleet(_Strict):
    """H2: PVDAQ 2107; real events masked then episodes injected ("injected") or used as silver labels ("silver")."""

    kind: Literal["pvdaq"] = "pvdaq"
    name: str
    role: Literal["held_out", "design"] = "held_out"
    system: Literal["2107", "9069"] = "2107"
    protocol: Literal["injected", "silver"]
    faulty_share: Annotated[float, Field(ge=0, le=0.5)] = 0.04
    zero_share: Annotated[float, Field(gt=0, lt=1)] = 0.01
    low_ratio: Annotated[float, Field(gt=0, lt=1)] = 0.8
    low_days: PositiveInt = 14


class HotFleet(_Strict):
    """H4: Hill of Towie; downtime episodes on Energy, or T13's AeroUp gain on 1 / Values."""

    kind: Literal["hill_of_towie"] = "hill_of_towie"
    name: str
    role: Literal["held_out", "design"] = "held_out"
    variant: Literal["downtime", "t13_gain"]
    downtime_classes: list[str] = ["fault", "commanded", "unavailable", "environment", "grid"]


FleetSpec = Annotated[SyntheticFleet | InjectedPVFleet | PvdaqFleet | CareFleet | HotFleet, Field(discriminator="kind")]


class DetectorSpec(_Strict):
    """One method: a ``PEER_METHODS`` name, how its label-free default is set, fixed keyword parameters."""

    method: str
    role: Literal["ours", "baseline", "ablation"]
    """"ablation" = not pre-registered, never counted for GC1-GC3."""
    default: Literal["conformal", "fleet_calibrated", "published"]
    window_factor: PositiveFloat = 1.0
    """Conformal only: W = max(min_window, ceil(factor * 2 * 100 DAYS_PER_MONTH / (B N))); 1 = pre-registered."""
    params: dict[str, Any] = {}

    @model_validator(mode="after")
    def _known(self) -> "DetectorSpec":
        if self.method not in PEER_METHODS:
            raise ValueError(f"unknown method {self.method!r}")
        if {"groups", "budget", "window", "threshold"} & set(self.params):
            raise ValueError("groups, budget, window and threshold are set by the experiment")
        return self


class Config(ExperimentConfig):
    fleet: FleetSpec
    groups: Literal["string", "fleet"]
    split: Literal["fleet", "unit"] = "fleet"
    split_min_units: PositiveInt = 3
    """A day is a valid history day of the fleet when at least this many units are observed ("fleet" split)."""
    burn_in: PositiveInt = 60
    budgets: Annotated[list[PositiveFloat], Field(min_length=1)] = [2.0, 5.0, 10.0]
    min_window: PositiveInt = 30
    detectors: dict[str, DetectorSpec]
    reference: str = "conformal_peer"
    """Detector name of ours (conformal); the equal-rate comparison matches to it."""
    equal_rate: list[str] = ["rule_xy"]
    lag: Annotated[int, Field(ge=0)] = 2
    grace: Annotated[int, Field(ge=0)] = 2

    @model_validator(mode="after")
    def _consistent(self) -> "Config":
        if self.reference not in self.detectors or self.detectors[self.reference].default != "conformal":
            raise ValueError("reference must name a detector with default = 'conformal'")
        if set(self.equal_rate) - set(self.detectors):
            raise ValueError("equal_rate names unknown detectors")
        real = self.fleet.kind in ("care", "hill_of_towie") or (
            self.fleet.kind == "pvdaq" and self.fleet.protocol == "silver"
        )
        if real and self.seeds != [0]:
            raise ValueError("a real fleet is one realisation: seeds = [0]")
        return self


# ─── Result ───────────────────────────────────────────────────────────────────


class EpisodeTable(_Strict):
    """Scored episodes (onset on or after the unit's entry), per (labels, seed) in onset order."""

    labels: list[str] = []
    seed: list[int] = []
    unit: list[str] = []
    cls: list[str] = []
    depth: list[float | None] = []
    onset: list[str] = []
    end: list[str] = []
    lost: list[float] = []
    """Lost energy of the episode after the unit's entry, as ``ticket_metrics`` sums it (0 on real fleets)."""


class SeedTable(_Strict):
    """Per (labels, seed): exposure, burn-in episodes, where its scored episodes sit in ``EpisodeTable``."""

    labels: list[str] = []
    seed: list[int] = []
    unit_months: list[float] = []
    n_units_monitored: list[int] = []
    n_burn_in: list[int] = []
    n_scored: list[int] = []
    ep_first: list[int] = []
    months: list[list[str]] = []
    unit_months_by_month: list[list[float]] = []


class RunTable(_Strict):
    """Per (seed, detector, mode, budget, labels)."""

    seed: list[int] = []
    detector: list[str] = []
    mode: list[str] = []
    """"default" (label-free), "matched" (clean copy), "equal_rate" (label-free, to conformal's ticket rate)."""
    budget: list[float | None] = []
    labels: list[str] = []
    threshold: list[float | None] = []
    """Threshold used (median over entry cohorts for fleet-calibrated; None = published default / conformal alpha)."""
    window: list[int | None] = []
    pi_hat: list[float | None] = []
    n_tickets: list[int] = []
    n_false: list[int] = []
    n_false_days: list[int] = []
    ewr: list[float | None] = []
    ticket_rate: list[float] = []
    """Label-free ticket rate (``peer.ticket_rate`` on the combined alarm frame)."""
    target_rate: list[float | None] = []
    """Equal-rate runs: conformal's label-free ticket rate at the budget."""
    clean_n_tickets: list[int | None] = []
    """Matched runs: tickets of the threshold on the clean copy's monitoring days (all false)."""
    pool_median: list[float | None] = []
    """Conformal default runs: median over monitored days of the trailing-window pool size."""
    min_rate: list[float | None] = []
    """Conformal default runs: smallest attainable alpha in budget units, 100 DAYS_PER_MONTH / pool, at the median pool
    (smallest p = 1 / |pool| after the p-value fix)."""
    ttd: list[list[int | None]] = []
    recovered: list[list[float]] = []
    n_false_by_month: list[list[int]] = []


class Result(ExperimentResult):
    fleet: str
    kind: str
    role: str
    feature: str
    n_masked: int
    """Unit-days set to NaN before the run (H2a: the real events; H3: days with < 3 turbines)."""
    n_units: int
    monitor_start: str
    """Earliest entry (first monitored day) over units and seeds."""
    entries: dict[str, str]
    """Real fleets: unit -> first monitored day (synthetic / injected: one common entry, see monitor_start)."""
    windows: dict[str, int]
    """Budget -> conformal window W (resolution rule)."""
    episodes: EpisodeTable
    seeds: SeedTable
    runs: RunTable


# ─── Fleets ───────────────────────────────────────────────────────────────────


class _Data(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    X: pd.DataFrame
    X_clean: pd.DataFrame | None
    lost_energy: pd.DataFrame
    labels: dict[str, pd.DataFrame]
    feature: str = "Values"
    n_masked: int = 0


def _noise_ramp(ef: EpisodeFleet, spec: SyntheticFleet, seed: int) -> EpisodeFleet:
    """Multiply each unit's relative deviation from its noise-free signal by a_t = growth^(t / (T - 1)).

    The noise-free signal s_t w_t g_i of ``make_synthetic_episodes`` is rebuilt from the same generator (its first
    two draws: weather, then gains); checks below fail loudly if the reconstruction is off. Episodes (constant
    relative deficits) are re-applied to the new clean copy, so labels, depths and onsets are unchanged.
    """
    T, n = spec.n_steps, spec.n_units
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    season = 1 + 0.5 * np.cos(2 * np.pi * (t - 171) / 365)
    weather = 1 - 0.7 * rng.beta(0.6, 1.2, T)
    gain = np.exp(spec.heterogeneity * rng.normal(size=n))
    signal = np.outer(season * weather, gain)
    clean = ef.X_clean["Values"].to_numpy()
    dev = clean / signal - 1
    if abs(np.median(np.median(dev, axis=1))) > 0.01 or not 0.6 * spec.noise < np.median(np.std(dev, axis=0)) < (
        1.6 * spec.noise
    ):
        raise RuntimeError("noise-free signal reconstruction failed (library generator changed?)")
    loss = np.zeros((T, n))
    units = ef.lost_energy.columns
    for row in ef.episodes.to_dict("records"):
        loss[(ef.X.index >= row["onset"]) & (ef.X.index <= row["end"]), units.get_loc(row["unit"])] = row["depth"]
    if not np.allclose(ef.X["Values"].to_numpy(), clean * (1 - loss)):
        raise RuntimeError("episode reconstruction failed")
    ramp = spec.noise_growth ** (t / (T - 1))
    new_clean = np.clip(signal * (1 + ramp[:, None] * dev), 0, None)
    new_faulty = new_clean * (1 - loss)
    cols = ef.X.columns
    return EpisodeFleet(
        X=pd.DataFrame(new_faulty, index=ef.X.index, columns=cols),
        X_clean=pd.DataFrame(new_clean, index=ef.X.index, columns=cols),
        lost_energy=pd.DataFrame(new_clean - new_faulty, index=ef.X.index, columns=units),
        y=ef.y,
        episodes=ef.episodes,
    )


def _deficit(X: pd.DataFrame, min_peers: int) -> pd.DataFrame:
    """-r (fleet peer residual, one group, no gate) on days with >= min_peers units; > 0 = underperforming."""
    y = X["Values"]
    peer = y.median(axis=1).where(y.notna().sum(axis=1) >= min_peers)
    return -(y.div(peer.where(peer > 0), axis=0) - 1)


def _status_episodes(spec: CareFleet, X: pd.DataFrame) -> pd.DataFrame:
    """Runs of >= 1 calendar day with >= ``down_share`` of the 144 steps in abnormal status, per turbine."""
    power, speed = CARE_PEER_SENSORS[spec.farm]
    _, status = load_care(spec.farm, label="status", features=[power, speed])
    steps = status.groupby(_norm(status.index).to_numpy()).sum()
    down = steps >= spec.down_share * CARE_STEPS_PER_DAY
    down = down.rename(columns=lambda u: f"care{spec.farm}.T{u.removeprefix('turbine-')}")
    units = X["Values"].columns
    down = down.reindex(index=X.index, columns=units, fill_value=False).astype(bool)
    deficit = _deficit(X, spec.min_peers)
    rows = []
    for unit in units:
        d = down[unit].to_numpy()
        edges = np.diff(np.concatenate([[0], d.astype(int), [0]]))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True):
            onset, end = X.index[a], X.index[b]
            rows.append({"unit": unit, "cls": "status_downtime", "depth": deficit.loc[onset:end, unit].mean(),
                         "onset": onset, "end": end})  # fmt: skip
    table = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype(
        {"depth": float, "onset": X.index.dtype, "end": X.index.dtype}
    )
    return table.sort_values(["onset", "unit"], ignore_index=True)


def _care(spec: CareFleet) -> _Data:
    X, events = care_peer_fleet(spec.farm)
    v0 = X["Values"]
    v = v0.where(v0.notna().sum(axis=1) >= spec.min_peers, axis=0)  # no peer reference on thin days
    X = pd.concat({"Values": v}, axis=1)
    n_masked = int((v0.notna() & v.isna()).to_numpy().sum())
    labels = {}
    if "event" in spec.labels:
        labels["event"] = events
    if "status" in spec.labels:
        labels["status"] = _status_episodes(spec, X)
    lost = pd.DataFrame(0.0, index=X.index, columns=v.columns)
    return _Data(X=X, X_clean=None, lost_energy=lost, labels=labels, n_masked=n_masked)


def _valid_runs(flag: pd.Series, valid: pd.Series) -> list[tuple[int, int]]:
    """(first, last) row positions of maximal runs of ``flag`` over the valid rows (invalid rows neither flag nor
    break a run); positions refer to the full index."""
    pos = np.flatnonzero(valid.to_numpy())
    f = flag.to_numpy()[pos].astype(int)
    edges = np.diff(np.concatenate([[0], f, [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(pos[a]), int(pos[b - 1])) for a, b in zip(starts, stops, strict=True)]


def _pvdaq_events(v: pd.DataFrame, spec: PvdaqFleet) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real events of a PVDAQ fleet by the fixed label-free rule (module docstring): (event unit-days, episodes).

    The reference of a unit is its peer-group median (group = name before the last "."), skipping missing units.
    """
    group = pd.Series(v.columns.str.rsplit(".", n=1).str[0], index=v.columns)
    fm = v.T.groupby(group).transform("median").T
    ratio = v / fm.where(fm > 0)
    base = ratio.median()
    zero = v.lt(spec.zero_share * fm) & fm.gt(0)
    low = ratio.lt(spec.low_ratio * base)
    event = pd.DataFrame(False, index=v.index, columns=v.columns)
    for unit in v.columns:
        valid = v[unit].notna()
        for a, b in _valid_runs(low[unit], valid):
            if valid.iloc[a : b + 1].sum() >= spec.low_days:
                event.iloc[a : b + 1, event.columns.get_loc(unit)] = True
        event[unit] |= zero[unit]
    rows = []
    for unit in v.columns:
        valid = v[unit].notna()
        for a, b in _valid_runs(event[unit], valid):
            days = valid.iloc[a : b + 1] & event[unit].iloc[a : b + 1]
            cls = "outage" if zero[unit].iloc[a : b + 1][days].all() else "partial"
            depth = float(1 - (ratio[unit].iloc[a : b + 1][days] / base[unit]).mean())
            rows.append({"unit": unit, "cls": cls, "depth": depth, "onset": v.index[a], "end": v.index[b]})
    table = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype(
        {"depth": float, "onset": v.index.dtype, "end": v.index.dtype}
    )
    return event & v.notna(), table.sort_values(["onset", "unit"], ignore_index=True)


def _pvdaq(spec: PvdaqFleet, seed: int, cache: dict[str, Any]) -> _Data:
    if "pvdaq" not in cache:
        cache["pvdaq"] = load_pvdaq_2107() if spec.system == "2107" else load_pvdaq_9069()
    X = cache["pvdaq"]
    v = X["Values"]
    event, real = _pvdaq_events(v, spec)
    if spec.protocol == "silver":
        lost = pd.DataFrame(0.0, index=X.index, columns=v.columns)
        return _Data(X=X, X_clean=None, lost_energy=lost, labels={"silver": real})
    masked = pd.concat({"Values": v.mask(event)}, axis=1)
    ef = inject_pv_episodes(masked, faulty_share=spec.faulty_share, seed=seed)
    return _Data(X=ef.X, X_clean=ef.X_clean, lost_energy=ef.lost_energy.fillna(0.0), labels={"injected": ef.episodes},
                 n_masked=int(event.to_numpy().sum()))  # fmt: skip


def _hot(spec: HotFleet) -> _Data:
    H, events = load_hill_of_towie()
    if spec.variant == "downtime":
        X = pd.concat({"Energy": H["Energy"]}, axis=1)
        down = events[events["cls"].isin(spec.downtime_classes)].reset_index(drop=True)
        lost = pd.DataFrame(0.0, index=X.index, columns=H["Energy"].columns)
        return _Data(X=X, X_clean=None, lost_energy=lost, labels={"downtime": down}, feature="Energy")
    up = events[events["cls"] == "upgrade"]
    t13 = up[up["unit"] == "hot.T13"]
    if len(t13) != 1:
        raise RuntimeError("expected one AeroUp row for T13")
    cut = up.loc[up["unit"] != "hot.T13", "onset"].min() - pd.Timedelta(days=1)
    v = H["Values"].loc[:cut]
    X = pd.concat({"Values": 1.0 / v.where(v > 0)}, axis=1)
    label = t13.assign(end=cut).reset_index(drop=True)
    lost = pd.DataFrame(0.0, index=X.index, columns=v.columns)
    return _Data(X=X, X_clean=None, lost_energy=lost, labels={"t13_gain": label})


def _fleet(config: Config, seed: int, cache: dict[str, Any]) -> _Data:
    spec = config.fleet
    if isinstance(spec, SyntheticFleet):
        ef = make_synthetic_episodes(
            n_units=spec.n_units, n_steps=spec.n_steps, faulty_share=spec.faulty_share, depths=tuple(spec.depths),
            heterogeneity=spec.heterogeneity, noise=spec.noise, rho=spec.rho, df=spec.df, seed=seed,
        )  # fmt: skip
        if spec.noise_growth != 1:
            ef = _noise_ramp(ef, spec, seed)
    elif isinstance(spec, PvdaqFleet):
        return _pvdaq(spec, seed, cache)
    elif isinstance(spec, HotFleet):
        if "hot" not in cache:
            cache["hot"] = _hot(spec)
        return cache["hot"]
    elif isinstance(spec, InjectedPVFleet):
        if "real" not in cache:
            cache["real"] = json_to_df(str(spec.data))
        ef = inject_pv_episodes(cache["real"], faulty_share=spec.faulty_share, seed=seed)
    else:
        if "care" not in cache:
            cache["care"] = _care(spec)
        return cache["care"]
    return _Data(X=ef.X, X_clean=ef.X_clean, lost_energy=ef.lost_energy, labels={"injected": ef.episodes})


# ─── Splits, detectors, scoring ───────────────────────────────────────────────


def _entries(X: pd.DataFrame, burn_in: int, feature: str, split: str, min_units: int) -> pd.Series:
    """Unit -> first monitored day: the day after the ``burn_in``-th valid day of the fleet ("fleet": >= min_units
    units observed; every unit with data after it) or of the unit ("unit"; units without one dropped)."""
    obs = X[feature].notna()
    valid = obs.to_numpy()
    out = {}
    if split == "fleet":
        pos = np.flatnonzero(obs.sum(axis=1).to_numpy() >= min_units)
        if len(pos) < burn_in or pos[burn_in - 1] + 1 >= len(X):
            raise ValueError("the fleet has no monitoring period after its history")
        entry = pos[burn_in - 1] + 1
        return pd.Series({u: X.index[entry] for u in obs.columns if valid[entry:, obs.columns.get_loc(u)].any()},
                         dtype=X.index.dtype)  # fmt: skip
    for j, unit in enumerate(obs.columns):
        pos = np.flatnonzero(valid[:, j])
        if len(pos) > burn_in and pos[burn_in - 1] + 1 < len(X):
            out[unit] = X.index[pos[burn_in - 1] + 1]
    return pd.Series(out, dtype=X.index.dtype)


def _cohorts(entries: pd.Series) -> list[tuple[pd.Timestamp, list[str]]]:
    out: list[tuple[pd.Timestamp, list[str]]] = []
    for e, g in entries.groupby(entries):
        stamp = pd.Timestamp(str(e))
        if not isinstance(stamp, pd.Timestamp):
            raise ValueError("entry is NaT")
        out.append((stamp, [str(u) for u in g.index]))
    return out


def _window(B: float, n_units: int, min_window: int, factor: float = 1.0) -> int:
    return max(min_window, math.ceil(factor * 2 * 100 * DAYS_PER_MONTH / (B * n_units)))


def _combined(
    X: pd.DataFrame,
    cohorts: list[tuple[pd.Timestamp, list[str]]],
    alarms_of: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Alarms on the monitored days of every unit (False before its entry), one detector run per entry cohort."""
    start = min(e for e, _ in cohorts)
    index = X.index[X.index >= start]
    units = [u for _, us in cohorts for u in us]
    out = pd.DataFrame(False, index=index, columns=pd.Index(units))
    for e, us in cohorts:
        a = alarms_of(X.loc[X.index < e], X.loc[X.index >= e])
        out.loc[a.index, us] = a[us].to_numpy(bool)
    return out.astype(bool)


def _pool(
    X: pd.DataFrame, cohorts, groups: Literal["string", "fleet"], smooth: int, window: int, feature: str
) -> tuple[float, float]:
    """Diagnostic: median trailing-window pool size of conformal_peer over monitored days, and its smallest rate."""
    r = peer_residuals(X, feature=feature, groups=groups, low_energy_gate=True)
    sizes = []
    for e, _ in cohorts:
        has_hist = r.loc[r.index < e].median().notna()
        z_ok = r.notna() & has_hist
        stat_ok = z_ok.rolling(smooth, min_periods=1).sum() >= max(1, smooth // 2)
        pool = stat_ok.sum(axis=1).rolling(window, min_periods=1).sum()
        sizes.append(pool.loc[pool.index >= e].to_numpy())
    med = float(np.median(np.concatenate(sizes)))
    return med, 100 * DAYS_PER_MONTH / med if med > 0 else float("inf")  # smallest p = 1 / |pool|


def _norm(times) -> pd.Series:
    """Dates (tz dropped, as the PV upload times are UTC) of ``times``."""
    s = pd.to_datetime(pd.Series(times))
    if s.dt.tz is not None:
        s = s.dt.tz_localize(None)
    return s.dt.normalize().reset_index(drop=True)


def _month(index: pd.Index) -> np.ndarray:
    """Calendar month "YYYY-MM" of each timestamp."""
    return _norm(index).dt.strftime("%Y-%m").to_numpy()


def _ticket_truth(tickets: pd.DataFrame, episodes: pd.DataFrame, grace: int) -> np.ndarray:
    """True where the ticket opens within [onset, end + grace] (dates) of an episode of its unit."""
    opens = _norm(tickets["open"]).to_numpy()
    out = np.zeros(len(tickets), dtype=bool)
    g = pd.Timedelta(days=grace)
    units = tickets["unit"].to_numpy()
    for unit, ep in episodes.groupby("unit"):
        mask = units == unit
        if not mask.any():
            continue
        on, en = _norm(ep["onset"]).to_numpy(), (_norm(ep["end"]) + g).to_numpy()
        o = opens[mask][:, None]
        out[mask] = ((o >= on) & (o <= en)).any(axis=1)
    return out


class _Ctx(BaseModel):
    """Scoring context of one (labels, seed)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    episodes: pd.DataFrame
    scored: pd.DataFrame
    lost: list[float]
    lost_energy: pd.DataFrame
    observed: pd.DataFrame
    entries: pd.Series
    cohorts: list[tuple[pd.Timestamp, list[str]]]
    months: list[str]
    lag: int
    grace: int


def _context(data: _Data, episodes: pd.DataFrame, entries: pd.Series, cohorts, config: Config) -> _Ctx:
    episodes = episodes[episodes["unit"].isin(entries.index)].reset_index(drop=True)
    entry = episodes["unit"].map(entries)
    scored = episodes[_norm(episodes["onset"]).to_numpy() >= _norm(entry).to_numpy()].reset_index(drop=True)
    lost = []
    days = _norm(data.lost_energy.index).to_numpy()
    for row in scored.to_dict("records"):
        s = data.lost_energy[row["unit"]]
        on = (days >= _norm([row["onset"]]).iloc[0]) & (days <= _norm([row["end"]]).iloc[0])
        lost.append(float(s[on & (s.index >= entries[row["unit"]])].sum()))
    observed = data.X[data.feature].notna()
    start = entries.min()
    months = sorted(set(_month(observed.index[observed.index >= start])))
    return _Ctx(
        episodes=episodes, scored=scored, lost=lost, lost_energy=data.lost_energy, observed=observed,
        entries=entries, cohorts=cohorts, months=months, lag=config.lag, grace=config.grace,
    )  # fmt: skip


def _exposure(ctx: _Ctx) -> tuple[float, list[float]]:
    total, by_month = 0.0, dict.fromkeys(ctx.months, 0.0)
    for e, us in ctx.cohorts:
        obs = ctx.observed.loc[ctx.observed.index >= e, us]
        total += float(obs.to_numpy().sum())
        per = obs.sum(axis=1).groupby(_month(obs.index)).sum()
        for m, v in per.items():
            by_month[str(m)] += float(v)
    return total / DAYS_PER_MONTH, [by_month[m] / DAYS_PER_MONTH for m in ctx.months]


def _score(alarms: pd.DataFrame, ctx: _Ctx, recall: bool) -> dict[str, Any]:
    """Counts summed over entry cohorts, per scored episode TTD and recovered share, false tickets by month."""
    tickets = tickets_from_alarms(alarms)
    n_tickets = n_false = 0
    false_days = 0.0
    single_cohort_ewr = None
    for e, us in ctx.cohorts:
        months = float(ctx.observed.loc[ctx.observed.index >= e, us].to_numpy().sum()) / DAYS_PER_MONTH
        if months <= 0:
            continue
        tk = tickets[tickets["unit"].isin(us)]
        m = ticket_metrics(
            tk, ctx.episodes[ctx.episodes["unit"].isin(us)], ctx.lost_energy[us], n_unit_months=months,
            lag=ctx.lag, grace=ctx.grace, monitor_start=e,
        )  # fmt: skip
        n_tickets += int(m["n_tickets"])
        n_false += int(m["n_false"])
        false_days += m["false_ticket_days_per_100_unit_months"] * months / 100
        if len(ctx.cohorts) == 1:
            single_cohort_ewr = m["ewr"]
    truth = _ticket_truth(tickets, ctx.episodes, ctx.grace)
    if int((~truth).sum()) != n_false or len(tickets) != n_tickets:
        raise RuntimeError(f"per-ticket recount {(~truth).sum()} / {len(tickets)} != {n_false} / {n_tickets}")
    opened = _month(pd.Index(tickets["open"]))
    by_month = [int(((opened == mo) & ~truth).sum()) for mo in ctx.months]
    ttd: list[int | None] = []
    rec: list[float] = []
    if recall:
        for k in range(len(ctx.scored)):
            row = ctx.scored.iloc[[k]]
            unit = row["unit"].iloc[0]
            s = ticket_metrics(
                tickets[tickets["unit"] == unit], row, ctx.lost_energy[[unit]], lag=ctx.lag, grace=ctx.grace,
                monitor_start=ctx.entries[unit],
            )  # fmt: skip
            ttd.append(int(s["ttd_median"]) if s["n_detected"] == 1 else None)
            rec.append(round(float(s["ewr"]), 6) if np.isfinite(s["ewr"]) else 0.0)
    lost = np.asarray(ctx.lost)
    ewr = float((np.asarray(rec) * lost).sum() / lost.sum()) if recall and len(lost) and lost.sum() > 0 else None
    if ewr is not None and single_cohort_ewr is not None and not np.isclose(ewr, single_cohort_ewr, atol=1e-5):
        raise RuntimeError(f"per-episode EWR {ewr} != pooled {single_cohort_ewr}")
    return {"n_tickets": n_tickets, "n_false": n_false, "n_false_days": round(false_days), "ewr": ewr,
            "ttd": ttd, "recovered": rec, "n_false_by_month": by_month}  # fmt: skip


def _append(table: BaseModel, **values: Any) -> None:
    for key, value in values.items():
        getattr(table, key).append(value)


# ─── Run ──────────────────────────────────────────────────────────────────────


class _Tables(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episodes: EpisodeTable = EpisodeTable()
    seeds: SeedTable = SeedTable()
    runs: RunTable = RunTable()


def _seed(config: Config, seed: int, data: _Data, out: _Tables) -> pd.Series:
    """All runs of one seed (one realisation on real fleets); returns the units' entries."""
    spec = config.fleet
    X = data.X
    n_units = X[data.feature].shape[1]
    entries = _entries(X, config.burn_in, data.feature, config.split, config.split_min_units)
    cohorts = _cohorts(entries)

    label_sets = list(data.labels)
    ctxs = {lab: _context(data, data.labels[lab], entries, cohorts, config) for lab in label_sets}
    if isinstance(spec, CareFleet) and spec.union_sensitivity and len(label_sets) > 1:  # sensitivity only
        union = pd.concat(list(data.labels.values()), ignore_index=True)
        ctxs["union"] = _context(data, union, entries, cohorts, config)
    for lab, ctx in ctxs.items():
        months, by_month = _exposure(ctx)
        ep_first = len(out.episodes.seed)
        if lab != "union":
            for row, lost in zip(ctx.scored.to_dict("records"), ctx.lost, strict=True):
                depth = None if not np.isfinite(row["depth"]) else float(row["depth"])
                _append(
                    out.episodes, labels=lab, seed=seed, unit=str(row["unit"]), cls=str(row["cls"]), depth=depth,
                    onset=_date(row["onset"]), end=_date(row["end"]), lost=lost,
                )  # fmt: skip
        _append(
            out.seeds, labels=lab, seed=seed, unit_months=months, n_units_monitored=len(entries),
            n_burn_in=len(ctx.episodes) - len(ctx.scored), n_scored=0 if lab == "union" else len(ctx.scored),
            ep_first=ep_first, months=ctx.months, unit_months_by_month=by_month,
        )  # fmt: skip

    def record(name: str, mode: str, B: float | None, alarms: pd.DataFrame, **extra: Any) -> None:
        rate = ticket_rate(alarms)
        for lab, ctx in ctxs.items():
            s = _score(alarms, ctx, recall=lab != "union")
            row = {"threshold": None, "window": None, "pi_hat": None, "target_rate": None,
                   "clean_n_tickets": None, "pool_median": None, "min_rate": None} | extra  # fmt: skip
            _append(out.runs, seed=seed, detector=name, mode=mode, budget=B, labels=lab, ticket_rate=rate, **s, **row)

    conf_rate: dict[float, float] = {}
    for name, det in config.detectors.items():
        fn = PEER_METHODS[det.method]
        params: dict[str, Any] = {**det.params, "groups": config.groups, "feature": data.feature}
        # label-free default
        if det.default == "published":
            record(name, "default", None, _combined(X, cohorts, _fixed(fn, params, None)))
        for B in [] if det.default == "published" else config.budgets:
            if det.default == "conformal":
                W = _window(B, n_units, config.min_window, det.window_factor)
                alarms = _combined(X, cohorts, _fixed(fn, {**params, "budget": B, "window": W}, None))
                pool, min_rate = _pool(X, cohorts, config.groups, int(params.get("smooth", 7)), W, data.feature)
                if name == config.reference:
                    conf_rate[B] = ticket_rate(alarms)
                record(name, "default", B, alarms, window=W, pool_median=pool, min_rate=min_rate)
            else:
                cals: list[Any] = []
                alarms = _combined(X, cohorts, _calibrated(fn, det.method, params, B, cals))
                record(name, "default", B, alarms, threshold=float(np.median([c.threshold for c in cals])),
                       pi_hat=float(np.median([c.faulty_share for c in cals])))  # fmt: skip
        # matched on the clean copy
        if data.X_clean is not None:
            if len(cohorts) != 1:
                raise RuntimeError("matched calibration needs one common split")
            e = cohorts[0][0]
            hist, mon = X.loc[X.index < e], X.loc[X.index >= e]
            Xc = data.X_clean
            hist_c, mon_c = Xc.loc[Xc.index < e], Xc.loc[Xc.index >= e]
            for B in config.budgets:
                p = dict(params)
                W = None
                if det.default == "conformal":
                    W = _window(B, n_units, config.min_window, det.window_factor)
                    p["window"] = W
                    thr = CONFORMAL_MATCH_FLOOR + matched_threshold(_shifted(fn), hist_c, mon_c, budget=B, **p)
                else:
                    thr = matched_threshold(det.method, hist_c, mon_c, budget=B, **p)
                clean = tickets_from_alarms(fn(hist_c, mon_c, threshold=thr, **p))
                record(name, "matched", B, fn(hist, mon, threshold=thr, **p), threshold=float(thr), window=W,
                       clean_n_tickets=len(clean))  # fmt: skip

    # label-free equal rate to conformal (no clean copy)
    if data.X_clean is None:
        for name in config.equal_rate:
            det = config.detectors[name]
            p = {**det.params, "groups": config.groups, "feature": data.feature}
            staggered = _staggered(PEER_METHODS[det.method], p, X, cohorts)
            for B in config.budgets:
                target = conf_rate[B]
                if target <= 0:
                    continue  # conformal raised no ticket; no positive rate to match
                thr = matched_threshold(staggered, X, None, budget=target)
                record(name, "equal_rate", B, staggered(X, None, threshold=thr), threshold=float(thr),
                       target_rate=target)  # fmt: skip
    return entries


def _date(t: Any) -> str:
    return str(_norm([t]).iloc[0].date())


def _fixed(fn: Callable[..., pd.DataFrame], params: dict[str, Any], threshold: float | None):
    def alarms(h: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        return fn(h, m, threshold=threshold, **params)

    return alarms


def _calibrated(fn: Callable[..., pd.DataFrame], method: str, params: dict[str, Any], budget: float, cals: list):
    def alarms(h: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        cal = calibrate_threshold(method, h, budget=budget, trim="fleet", **params)
        cals.append(cal)
        return fn(h, m, threshold=cal.threshold, **params)

    return alarms


def _shifted(fn: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
    """conformal_peer with its knob shifted by CONFORMAL_MATCH_FLOOR (bisection from alpha = 0.1)."""

    def conformal_peer_shifted(h, m=None, threshold: float = 0.0, **q):
        return fn(h, m, threshold=CONFORMAL_MATCH_FLOOR + threshold, **q)

    return conformal_peer_shifted


def _staggered(fn: Callable[..., pd.DataFrame], params: dict[str, Any], X: pd.DataFrame, cohorts):
    """A detector over the entry cohorts with the ``fn(X_history, X_monitor, threshold)`` signature (frames unused)."""

    def staggered(X_history, X_monitor=None, threshold: float | None = None):
        return _combined(X, cohorts, _fixed(fn, params, threshold))

    return staggered


def run(config: Config) -> Result:
    spec = config.fleet
    cache: dict[str, Any] = {}
    out = _Tables()
    first = None
    entries_out: dict[str, str] = {}
    n_units, feature, n_masked = 0, "Values", 0
    for seed in config.seeds:
        data = _fleet(config, seed, cache)
        feature, n_masked = data.feature, data.n_masked
        n_units = data.X[feature].shape[1]
        entries = _seed(config, seed, data, out)
        first = entries.min() if first is None else min(first, entries.min())
        if spec.kind != "synthetic" and spec.role == "held_out" and len(set(entries)) > 1:
            entries_out = {str(u): _date(e) for u, e in entries.items()}
    windows = {str(B): _window(B, n_units, config.min_window) for B in config.budgets}
    return Result(
        fleet=spec.name, kind=spec.kind, role=spec.role, feature=feature, n_masked=n_masked, n_units=n_units,
        monitor_start=str(first),
        entries=entries_out, windows=windows, episodes=out.episodes, seeds=out.seeds, runs=out.runs,
    )  # fmt: skip
