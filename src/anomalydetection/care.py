"""CARE to Compare native protocol (Gück et al. 2024) for fleet-peer detectors.

CARE gives 95 event datasets, one turbine each: a training part and a prediction part with one event (an anomaly
period before a fault, or normal behaviour). A method must label every 10-min step of the prediction part; the CARE
score then combines the point F0.5 on anomaly events (coverage), a weighted earliness score, an event F0.5 after a
criticality counter (reliability) and the accuracy on normal events (weights 1, 1, 1, 2).

This module provides what the package ``EnergyFaultDetector`` (commit 43ee4a2) provides for the score, without its
TensorFlow dependency, plus the adapter that lets fleet-peer detectors run per event:

- ``care_windows``: per event dataset the time stamps, status, event interval, and its place on the farm clock.
- ``care_evaluate_event`` / ``care_score``: port of ``CAREScore.evaluate_event`` / ``get_final_score`` (tested against
  the package's outputs: ``tests/test_care.py`` fixture and ``experiments/care_repro.py``'s equality check).
- ``care_fleet_frames``, ``care_event_fleet``: 10-min power / wind of all turbines on the farm clock, and the daily peer
  proxy of one event with the target turbine restricted to its own dataset window.
- ``peer_stat_10min``: a native 10-min peer statistic (trailing 24 h gated mean, cross-sectional robust z).
- ``broadcast_daily``: map a daily alarm state to the 10-min steps of the prediction window.
"""

import zipfile
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, DirectoryPath, PositiveInt

from anomalydetection._validation import Fraction, NonNegative, validated
from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.datasets import _CARE_OFF_CLOCK, _CARE_SHIFT, CARE_PEER_SENSORS, CARE_ZIP, EXTERNAL_DIR, load_care

STEPS_PER_DAY = 144
CRITICALITY_THRESHOLD = 72
MIN_PEERS = 3
"""Turbines (the target included) with a value needed for a peer statistic at a time (as ``care_peer_fleet``)."""

_IGNORE_NORMAL_INDEX = {"A": True, "B": False, "C": False}
"""EnergyFaultDetector's notebook: farm A status is derived from the failure log, so it is ignored in scoring."""


# ─── Event windows ────────────────────────────────────────────────────────────


class CareEvent(BaseModel):
    """One CARE event dataset: its prediction part (original time stamps), status, labels, place on the farm clock."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    farm: Literal["A", "B", "C"]
    event_id: int
    asset_id: int
    label: Literal["anomaly", "normal"]
    event_start: pd.Timestamp
    event_end: pd.Timestamp
    train_start: pd.Timestamp
    time: pd.DatetimeIndex
    """Time stamps of the prediction part, as given in the file (anonymised, not on the farm clock)."""
    normal: np.ndarray
    """Status 0 (normal operation) per prediction step: the package's ``normal_index``."""
    shift: pd.Timedelta
    """Add to the file's time stamps to put the dataset on the farm clock (``datasets._CARE_SHIFT``)."""
    on_clock: bool
    """False for farm-C datasets that fit no common clock (``datasets._CARE_OFF_CLOCK``): no peers can be found."""
    n_train: int


def _farm_prefix(farm: str) -> str:
    return f"CARE_To_Compare/Wind Farm {farm}/"


@validated
def care_windows(farm: Literal["A", "B", "C"], root: DirectoryPath = EXTERNAL_DIR) -> list[CareEvent]:
    """Read the prediction part, status and event interval of every event dataset of one farm (archive read in place).

    Only ``time_stamp``, ``train_test`` and ``status_type_id`` are parsed. Farm C takes a few minutes (290 MB files).
    Events are returned in ``event_id`` order. The result is not cached here; ``experiments/care_native.py`` loads
    each farm once per run.
    """
    prefix = _farm_prefix(farm)
    shift = {e: pd.Timedelta(d) for e, d in _CARE_SHIFT[farm].items()}
    events: list[CareEvent] = []
    with zipfile.ZipFile(root / CARE_ZIP) as archive:
        info = pd.read_csv(
            archive.open(prefix + "event_info.csv"), sep=";", parse_dates=["event_start", "event_end"]
        ).rename(columns={"asset": "asset_id"})
        for row in info.sort_values("event_id").to_dict("records"):
            data = pd.read_csv(
                archive.open(f"{prefix}datasets/{row['event_id']}.csv"),
                sep=";",
                usecols=["time_stamp", "train_test", "status_type_id"],
                parse_dates=["time_stamp"],
            )
            pred = data[data["train_test"] == "prediction"]
            train = data[data["train_test"] == "train"]
            events.append(
                CareEvent(
                    farm=farm,
                    event_id=int(row["event_id"]),
                    asset_id=int(row["asset_id"]),
                    label=str(row["event_label"]),  # ty: ignore[invalid-argument-type]
                    event_start=row["event_start"],
                    event_end=row["event_end"],
                    train_start=train["time_stamp"].min(),
                    time=pd.DatetimeIndex(pred["time_stamp"]),
                    normal=(pred["status_type_id"] == 0).to_numpy(),
                    shift=shift.get(int(row["event_id"]), pd.Timedelta(0)),
                    on_clock=int(row["event_id"]) not in _CARE_OFF_CLOCK[farm],
                    n_train=len(train),
                )
            )
    return events


# ─── The CARE score (port of EnergyFaultDetector's CAREScore) ──────────────────


class EventEval(BaseModel):
    """Outcome of ``care_evaluate_event`` (the fields of ``CAREScore.evaluate_event``'s record)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: int
    label: Literal["anomaly", "normal"]
    weighted_score: float
    max_criticality: int
    early_detection_days: float
    """Days from the first criticality >= threshold to ``event_end`` (NaN: not detected, or a normal event)."""
    f_beta_score: float
    accuracy: float
    tp: int
    fp: int
    tn: int
    fn: int


class CareScore(BaseModel):
    """Final score and sub-scores (``CAREScore.get_final_score`` and its ``calculate_*`` helpers)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float
    coverage: float
    earliness: float
    reliability: float
    accuracy: float
    n_anomaly: int
    n_normal: int
    n_detected_anomaly: int
    """Anomaly events whose criticality reached the threshold (true positives of the reliability F-score)."""
    n_detected_normal: int
    """Normal events with an alarm (criticality reached the threshold): Haneef 2026's 'normal cases with alarms'."""
    special_case: Literal["", "no_detection", "accuracy_below_half"]


def _fbeta(tp: int, fp: int, fn: int, beta: float) -> float:
    b2 = beta**2
    den = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / den) if den > 0 else 0.0


def _criticality(anomalies: np.ndarray, normal: np.ndarray, cap: int = 1000) -> np.ndarray:
    """Counter +1 on an alarm in normal operation, -1 on none in normal operation, 0 otherwise; floored at 0."""
    delta = np.where(normal & anomalies, 1, np.where(normal & ~anomalies, -1, 0))
    out = np.empty(len(delta), dtype=np.int64)
    c = 0
    for i, d in enumerate(delta):
        c = max(0, min(cap, c + int(d)))
        out[i] = c
    return out


def _weighted_score(pred: np.ndarray, start_of_descend: tuple[int, int] = (1, 4)) -> float:
    """Earliness: weights 1 for the first quarter of the event, then falling linearly to 0 at the end."""
    n = len(pred)
    num, den = start_of_descend
    scale = int(den)
    frac = num / den
    scaled = n * scale
    cp = int(scaled * frac)
    x = np.linspace(0, scale, scaled)
    w = np.zeros(scaled)
    w[:cp] = scale
    slope = 1 / (1 - frac)
    w[cp:] = scale / (1 - frac) - slope * x[cp:]
    w = w[::scale] / scale
    return float(np.sum(pred * w) / np.sum(w))


@validated
def care_evaluate_event(
    time: pd.DatetimeIndex,
    predicted: np.ndarray,
    normal: np.ndarray,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    label: Literal["anomaly", "normal"],
    event_id: int = 0,
    ignore_normal_index: bool = False,
    criticality_threshold: PositiveInt = CRITICALITY_THRESHOLD,
    coverage_beta: float = 0.5,
) -> EventEval:
    """Per-event quantities of the CARE score, as ``CAREScore.evaluate_event`` (no capping at the event end).

    Parameters
        ----------
        time:
            time stamps of the prediction part, sorted (a stable sort is applied).
        predicted:
            bool per step, True = anomaly predicted.
        normal:
            bool per step, True = status normal (``status_type_id == 0``).
        event_start, event_end:
            the event interval in the same time stamps as ``time``.
        label:
            ``"anomaly"`` or ``"normal"`` (the dataset's event label).
        ignore_normal_index:
            True: every step counts as normal operation (farm A).
        criticality_threshold, coverage_beta:
            CARE defaults 72 and 0.5.

    Returns
        -------
        EventEval
    """
    order = np.argsort(time.values, kind="stable")
    t = time.values[order]
    pred = np.asarray(predicted, dtype=bool)[order]
    norm = np.ones(len(t), dtype=bool) if ignore_normal_index else np.asarray(normal, dtype=bool)[order]
    lo = int(np.searchsorted(t, np.datetime64(event_start), side="left"))
    hi = int(np.searchsorted(t, np.datetime64(event_end), side="right"))
    if hi <= lo:
        raise ValueError("No event data could be selected.")
    truth = ~norm
    if label == "anomaly":
        truth = truth.copy()
        truth[lo:hi] = True
    ws = _weighted_score(pred[lo:hi]) if label == "anomaly" else float("nan")
    crit = _criticality(pred[:hi], norm[:hi])
    reached = np.flatnonzero(crit >= criticality_threshold)
    early = (
        float((np.datetime64(event_end) - t[reached[0]]) / np.timedelta64(1, "D"))
        if label == "anomaly" and len(reached)
        else float("nan")
    )
    y, p = truth[norm], pred[norm]
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    return EventEval(
        event_id=event_id,
        label=label,
        weighted_score=ws,
        max_criticality=int(crit.max()),
        early_detection_days=early,
        f_beta_score=_fbeta(tp, fp, fn, coverage_beta) if label == "anomaly" else float("nan"),
        accuracy=float((tp + tn) / max(tp + fp + fn + tn, 1)),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


@validated
def care_pack_eval(event: EventEval) -> str:
    """Compact text of an ``EventEval``: ``weighted_score|max_criticality|tp|fp|tn|fn`` (``nan`` for normal events).

    The other fields follow from these (accuracy and F-beta from the counts); the text keeps run results small and
    exact (shortest round-trip float). ``care_unpack_eval`` inverts it.
    """
    return f"{event.weighted_score!r}|{event.max_criticality}|{event.tp}|{event.fp}|{event.tn}|{event.fn}"


@validated
def care_unpack_eval(
    text: str, event_id: int, label: Literal["anomaly", "normal"], coverage_beta: float = 0.5
) -> EventEval:
    """Inverse of ``care_pack_eval`` (``early_detection_days`` is not stored: NaN)."""
    ws, crit, tp, fp, tn, fn = text.split("|")
    n_tp, n_fp, n_tn, n_fn = int(tp), int(fp), int(tn), int(fn)
    return EventEval(
        event_id=event_id,
        label=label,
        weighted_score=float(ws),
        max_criticality=int(crit),
        early_detection_days=float("nan"),
        f_beta_score=_fbeta(n_tp, n_fp, n_fn, coverage_beta) if label == "anomaly" else float("nan"),
        accuracy=float((n_tp + n_tn) / max(n_tp + n_fp + n_fn + n_tn, 1)),
        tp=n_tp,
        fp=n_fp,
        tn=n_tn,
        fn=n_fn,
    )


@validated
def care_score(
    events: list[EventEval],
    criticality_threshold: PositiveInt = CRITICALITY_THRESHOLD,
    reliability_beta: float = 0.5,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 2.0),
) -> CareScore:
    """CARE score of evaluated events, as ``CAREScore.get_final_score`` (weights: coverage, earliness, reliability,
    accuracy). 0 if no event reached the criticality threshold; the mean normal-event accuracy if it is <= 0.5.

    Raises ``ValueError`` without at least one anomaly and one normal event.
    """
    anomaly = [e for e in events if e.label == "anomaly"]
    normal = [e for e in events if e.label == "normal"]
    if not anomaly or not normal:
        raise ValueError("To calculate the CARE Score, we need at least 1 normal event and 1 anomalous event.")
    detected = {e.event_id: e.max_criticality >= criticality_threshold for e in events}
    tp = sum(detected[e.event_id] for e in anomaly)
    fp = sum(detected[e.event_id] for e in normal)
    fn = len(anomaly) - tp
    cov = float(np.mean([e.f_beta_score for e in anomaly]))
    ear = float(np.mean([e.weighted_score for e in anomaly]))
    acc = float(np.mean([e.accuracy for e in normal]))
    rel = _fbeta(tp, fp, fn, reliability_beta)
    w_cov, w_ear, w_rel, w_acc = weights
    if tp + fp == 0:
        score, case = 0.0, "no_detection"
    elif acc <= 0.5:
        score, case = acc, "accuracy_below_half"
    else:
        score = (acc * w_acc + ear * w_ear + cov * w_cov + rel * w_rel) / sum(weights)
        case = ""
    return CareScore(
        score=score, coverage=cov, earliness=ear, reliability=rel, accuracy=acc, n_anomaly=len(anomaly),
        n_normal=len(normal), n_detected_anomaly=tp, n_detected_normal=fp, special_case=case,
    )  # fmt: skip


@validated
def care_ignore_normal_index(farm: Literal["A", "B", "C"]) -> bool:
    """Whether the package's notebook ignores the status mask in scoring for this farm (A: True)."""
    return _IGNORE_NORMAL_INDEX[farm]


# ─── Fleet frames and the per-event peer fleet ─────────────────────────────────


@validated
def care_fleet_frames(
    farm: Literal["A", "B", "C"], root: DirectoryPath = EXTERNAL_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """10-min active power (fraction of rated) and wind speed of every turbine on the farm clock.

    Same clock correction, window linking and dropped farm-C windows as ``datasets.load_care`` (columns are
    ``care<farm>.T<asset_id>``, one peer group per farm). Returns ``(power, wind)``, time x unit, float.
    """
    power, speed = CARE_PEER_SENSORS[farm]
    x, _ = load_care(farm, features=[power, speed], root=root)
    units = {u: f"care{farm}.T{u.removeprefix('turbine-')}" for u in x.columns.get_level_values(1).unique()}
    return x[power].astype(float).rename(columns=units), x[speed].astype(float).rename(columns=units)


@validated
def care_unit_name(farm: Literal["A", "B", "C"], asset_id: int) -> str:
    """Unit name of a turbine in ``care_fleet_frames``."""
    return f"care{farm}.T{asset_id}"


def _own_window(frame: pd.DataFrame, unit: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    out = frame.loc[frame.index <= hi].copy()
    out.loc[out.index < lo, unit] = np.nan
    return out


@validated
def care_event_frames(
    power: pd.DataFrame, wind: pd.DataFrame, event: CareEvent
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """10-min power and wind of one event's fleet: the target restricted to its own dataset window, no later rows.

    The target turbine's values are NaN outside ``[train_start, last prediction step]`` of this dataset (farm clock), so
    its history is CARE's training part, not other events' windows of the same turbine. Rows after the last prediction
    step are dropped for every turbine (causality). Returns ``(power, wind, first_prediction_step)``.
    """
    unit = care_unit_name(event.farm, event.asset_id)
    lo = event.train_start + event.shift
    hi = event.time.max() + event.shift
    return (
        _own_window(power, unit, lo, hi),
        _own_window(wind, unit, lo, hi),
        event.time.min() + event.shift,
    )


def _daily_proxy(
    p: pd.DataFrame, w: pd.DataFrame, wind: tuple[float, float], min_valid: float, min_steps: int
) -> pd.DataFrame:
    """The daily production proxy of ``datasets.care_peer_fleet`` (same formula) from 10-min frames."""
    day = pd.DatetimeIndex(p.index).normalize()  # ty: ignore[unresolved-attribute]
    gated = p.where(w.median(axis=1).between(*wind), axis=0)
    enough = (p.notna().groupby(day).sum() >= min_valid * STEPS_PER_DAY) & (
        gated.notna().groupby(day).sum() >= min_steps
    )
    y = gated.groupby(day).mean().where(enough)
    return y.reindex(pd.date_range(y.index.min(), y.index.max(), freq="D"))


@validated
def care_event_fleet(
    power: pd.DataFrame,
    wind: pd.DataFrame,
    event: CareEvent,
    wind_band: tuple[NonNegative, NonNegative] = (4.0, 12.0),
    min_valid: Fraction = 0.5,
    min_steps: PositiveInt = 6,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Daily peer fleet of one event: the target turbine sees only its own dataset window, the peers all they have.

    The target's 10-min power and wind are set to NaN outside ``[train_start, last prediction step]`` of this dataset
    (on the farm clock), so its history is CARE's training part, not other events' windows of the same turbine.
    Rows after the last prediction step are dropped for every turbine (causality). Days with < ``MIN_PEERS`` turbines
    with a proxy are NaN (as E12 / E17). ``hist_end`` is the first calendar day that starts at or after the first
    prediction step: history = whole days before it.

    Returns
    -------
    X, hist_end, last_day
        ``X``: day x ("Values", unit) proxy (``datasets.care_peer_fleet``'s formula), ``hist_end`` the first monitored
        day, ``last_day`` the day of the last prediction step. ``X`` is empty of monitored days (``hist_end >
        last_day``) when the prediction part lies within one partial day.
    """
    p, w, first_pred = care_event_frames(power, wind, event)
    hi = event.time.max() + event.shift
    y = _daily_proxy(p, w, wind_band, min_valid, min_steps)
    y.loc[(y.notna().sum(axis=1) < MIN_PEERS).to_numpy()] = np.nan
    hist_end = first_pred.ceil("D")
    return pd.concat({"Values": y}, axis=1), hist_end, hi.normalize()


@validated
def peer_stat_10min(
    power: pd.DataFrame,
    wind: pd.DataFrame,
    hist_end: pd.Timestamp,
    wind_band: tuple[NonNegative, NonNegative] = (4.0, 12.0),
    window: PositiveInt = STEPS_PER_DAY,
    min_valid: Fraction = 0.5,
    min_steps: PositiveInt = 6,
) -> pd.DataFrame:
    """Native 10-min peer score (lower = worse), the 10-min variant of ``daily_z`` (E15).

    At every step: gated power (steps whose fleet-median wind speed lies in ``wind_band``) averaged over the trailing
    ``window`` steps (default 24 h, causal), valid with >= ``min_valid`` of the window's steps present and
    >= ``min_steps`` gated; peer residual y_i / median_j y_j - 1 over the turbines valid at that step
    (>= ``MIN_PEERS``), centred on the turbine's median over the steps before ``hist_end``; score = cross-sectional
    robust z of the centred residuals at that step ((c - median) / (1.4826 MAD), NaN if MAD = 0).

    Returns
    -------
    pd.DataFrame, time x unit, same index as ``power``.
    """
    gated = power.where(wind.median(axis=1).between(*wind_band), axis=0)
    mean = gated.rolling(window, min_periods=min_steps).mean()
    present = power.notna().rolling(window, min_periods=1).sum()
    y = mean.where(present >= min_valid * window)
    y = y.where(y.notna().sum(axis=1) >= MIN_PEERS)
    peer = y.median(axis=1)
    r = y.div(peer.where(peer > 0), axis=0) - 1
    c = r - r.loc[r.index < hist_end].median()
    dev = c.sub(c.median(axis=1), axis=0)
    mad = MAD_TO_SIGMA * dev.abs().median(axis=1)
    return dev.div(mad.where(mad > 0), axis=0)


@validated
def broadcast_daily(alarm: pd.Series, steps: pd.DatetimeIndex, lag_days: Literal[0, 1] = 1) -> np.ndarray:
    """Alarm state of each prediction step from a daily alarm series (index = calendar days, bool).

    ``lag_days=1`` (causal): step on day d takes the state of day d - 1, which is known at the end of that day;
    ``lag_days=0`` takes the state of day d itself (uses data later than the step; for sensitivity only). Steps whose
    source day is not in ``alarm`` (before the monitored days) are False.
    """
    src = (steps.normalize() - pd.Timedelta(days=lag_days)).to_numpy()  # ty: ignore[unresolved-attribute]
    out = alarm.astype(bool).reindex(pd.DatetimeIndex(src), fill_value=False)
    return out.to_numpy(dtype=bool)
