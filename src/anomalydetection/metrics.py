"""Benchmark metrics: contamination estimation error and alarm performance against exact labels.

Undefined metrics (e.g. precision without alarms, AUPRC without positives) are NaN, never a warning; per-unit means
skip the units where the metric is undefined.
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from anomalydetection._validation import validated


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


@validated
def estimation_error(c_hat: pd.Series, c: pd.Series) -> dict[str, float]:
    """Compare estimated with true per-unit contamination.

    Parameters
        ----------
        c_hat:
            estimated contamination, indexed by unit.
        c:
            true contamination, indexed by the same units (any order).

    Returns
        -------
        dict with ``mae`` and ``median_ae`` (of ``|c_hat - c|``), ``bias`` (mean of ``c_hat - c``), the rank
        correlations ``spearman`` and ``kendall`` (NaN if either side is constant or has fewer than 2 units), and ``n``.
    """
    if set(c_hat.index) != set(c.index) or not c.index.is_unique:
        raise ValueError("c_hat and c must cover the same unique units")
    c_hat = c_hat.loc[c.index].astype(float)
    err = c_hat - c.astype(float)
    ranked = len(c) >= 2 and c_hat.nunique() > 1 and c.nunique() > 1
    return {
        "mae": float(err.abs().mean()),
        "median_ae": float(err.abs().median()),
        "bias": float(err.mean()),
        "spearman": float(spearmanr(c_hat, c).statistic) if ranked else float("nan"),
        "kendall": float(kendalltau(c_hat, c).statistic) if ranked else float("nan"),
        "n": len(c),
    }


def _rates(alarm: np.ndarray, label: np.ndarray) -> dict[str, float]:
    tp = int((alarm & label).sum())
    fp = int((alarm & ~label).sum())
    fn = int((~alarm & label).sum())
    tn = int((~alarm & ~label).sum())
    return {
        "far": _ratio(fp, fp + tn),
        "mar": _ratio(fn, fn + tp),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _ranking(score: np.ndarray, label: np.ndarray) -> dict[str, float]:
    has_pos, has_neg = label.any(), not label.all()
    return {
        "auprc": float(average_precision_score(label, score)) if has_pos else float("nan"),
        "auroc": float(roc_auc_score(label, score)) if has_pos and has_neg else float("nan"),
    }


def _delays(alarm: np.ndarray, label: np.ndarray) -> tuple[list[int], int]:
    """Delays (steps from onset to the first alarm inside the segment) of detected segments, and the missed count.

    A segment that is already running at step 0 started before the window (e.g. in the train split); its onset is
    unknown, so it is left out of both.
    """
    edges = np.diff(np.concatenate([[0], label.astype(np.int8), [0]]))
    delays, missed = [], 0
    for onset, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if onset == 0:
            continue
        hits = np.flatnonzero(alarm[onset:end])
        if hits.size:
            delays.append(int(hits[0]))
        else:
            missed += 1
    return delays, missed


@validated
def detection_metrics(alarms: pd.DataFrame, scores: pd.DataFrame, y: pd.DataFrame) -> dict[str, float]:
    """Alarm performance of a fleet method against exact sample labels (all time x unit).

    Pooled metrics count every unit-step once: ``far = FP / (FP + TN)``, ``mar = FN / (FN + TP)`` (Xu et al. 2012),
    ``precision``, ``recall``, ``f1``, ``auprc`` (average precision of the scores) and ``auroc``, plus the raw counts
    and ``false_alarms_per_unit_step = FP / (units x steps)``. ``unit_<metric>`` is the mean over units where the
    metric is defined (AUPRC needs a positive, AUROC both classes, precision an alarm).

    Alarm delay: every maximal run of labelled samples of a unit is a fault segment. A segment is detected when an
    alarm falls inside it; its delay is the number of steps from the onset to that first alarm (0 = alarm at onset).
    ``mean_delay`` averages detected segments, ``missed_segment_share`` is the share of segments without any alarm,
    ``n_segments`` their count. Segments already running at the first step (left-censored) are excluded.

    Parameters
        ----------
        alarms:
            bool alarms, time x unit.
        scores:
            anomaly scores (higher = more anomalous), time x unit.
        y:
            bool labels, time x unit; ``alarms`` and ``scores`` must have the same index and unique units (any order).

    Returns
        -------
        dict of metric name to value; NaN where undefined.
    """
    for name, frame in (("alarms", alarms), ("scores", scores)):
        if not frame.index.equals(y.index) or not frame.columns.is_unique or set(frame.columns) != set(y.columns):
            raise ValueError(f"{name} must have the index and the unique units of y")
    a = alarms[y.columns].to_numpy(dtype=bool)
    s = scores[y.columns].to_numpy(dtype=float)
    lab = y.to_numpy(dtype=bool)

    out: dict[str, float] = {**_rates(a.ravel(), lab.ravel()), **_ranking(s.ravel(), lab.ravel())}
    out["false_alarms_per_unit_step"] = _ratio(out["fp"], lab.size)
    per_unit = pd.DataFrame(
        [{**_rates(a[:, j], lab[:, j]), **_ranking(s[:, j], lab[:, j])} for j in range(lab.shape[1])]
    )
    for key in ("far", "mar", "precision", "recall", "f1", "auprc", "auroc"):
        out[f"unit_{key}"] = float(per_unit[key].mean()) if len(per_unit) else float("nan")

    delays, missed = [], 0
    for j in range(lab.shape[1]):
        unit_delays, unit_missed = _delays(a[:, j], lab[:, j])
        delays += unit_delays
        missed += unit_missed
    n_segments = len(delays) + missed
    out["mean_delay"] = float(np.mean(delays)) if delays else float("nan")
    out["missed_segment_share"] = _ratio(missed, n_segments)
    out["n_segments"] = n_segments
    return out
