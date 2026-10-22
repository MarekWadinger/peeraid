"""Aligned competitors of the fleet problem and the transferred scorers of their own metrics.

See ``research/baselines.md``.

Detectors (daily fleet frames, time x (feature, unit), as ``peer``): ``cambron_ewma`` (Cambron 2018), ``papatheou_evs``
(Papatheou 2015), ``ali_peer_scores`` / ``ali_peer_alarms`` (Ali 2026, port of ``anomaly4.py`` at commit ``c3c128a``),
``zhao_outside`` / ``zhao_daily_report`` (Zhao 2019, per-day report). Scorers of the competitors' own metrics:
``horizon_prf`` (Gabel 2012), ``top_k_accuracy`` (Zhao 2019), ``nmdd`` and ``cumulative_false_curve`` (Farouq 2022).
Every deviation from a paper is written in the function's docstring. All detectors are causal: the statistic on day t
uses rows <= t, thresholds and reference periods use the history only.
"""

import warnings
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, PositiveInt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from anomalydetection._validation import OpenFraction, validated
from anomalydetection.peer import Groups, _peer_groups

_EPS = 1e-12

# ─── Cambron 2018 ─────────────────────────────────────────────────────────────────────────────────────────────


def _others_mean(y: pd.DataFrame, group_of: pd.Series) -> pd.DataFrame:
    """Mean over the other units of the group on each day (NaN-skipping; NaN when no other unit is valid)."""
    values = y.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    labels = group_of.to_numpy()
    for g in np.unique(labels):
        cols = np.flatnonzero(labels == g)
        block = values[:, cols]
        total = np.nansum(block, axis=1, keepdims=True)
        cnt = np.sum(~np.isnan(block), axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, cols] = (total - np.nan_to_num(block)) / (cnt - (~np.isnan(block)))
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _cambron_core(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, lam: float, groups: Groups, feature: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(EWMA z on every row, sigma_i, enough-history flag) of the Cambron chart (history rows first)."""
    full = pd.concat([X_history, X_monitor])
    y = full.xs(feature, level=0, axis=1).astype(float)
    others = _others_mean(y, _peer_groups(y.columns, groups))
    d = (y / others.where(others > 0) - 1).to_numpy(dtype=float)
    h = len(X_history)
    hist = d[:h]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(hist, axis=0)
        sd = np.nanstd(hist, axis=0, ddof=1)
    enough = np.sum(~np.isnan(hist), axis=0) >= 30
    z = np.zeros(d.shape[1])
    zs = np.zeros(d.shape)
    for t in range(len(d)):
        valid = ~np.isnan(d[t])
        z = np.where(valid, lam * (np.nan_to_num(d[t]) - np.nan_to_num(m)) + (1 - lam) * z, z)
        zs[t] = z
    return zs, sd, enough


@validated
def cambron_statistic(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame,
    lam: OpenFraction = 0.3,
    groups: Groups = "fleet",
    feature: str = "Values",
) -> pd.DataFrame:
    """Standardised deficit of the Cambron EWMA chart: -z_t / (sigma_i sqrt(lam / (2 - lam))), monitored days x unit.

    The chart of ``cambron_ewma`` alarms when this exceeds k. Units with fewer than 30 valid history days are NaN;
    a unit with zero reference sigma gets +inf on a deficit and 0 otherwise.

    Parameters
        ----------
        X_history, X_monitor, lam, groups, feature:
            as ``cambron_ewma``.

    Returns
        -------
        pd.DataFrame, monitored days x unit, float.
    """
    zs, sd, enough = _cambron_core(X_history, X_monitor, lam, groups, feature)
    scale = sd * np.sqrt(lam / (2 - lam))
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(scale > 0, -zs / scale, np.where(-zs > 0, np.inf, 0.0))
    stat[:, ~(enough & np.isfinite(scale))] = np.nan
    cols = X_monitor.xs(feature, level=0, axis=1).columns
    return pd.DataFrame(stat[len(X_history) :], index=X_monitor.index, columns=cols)


@validated
def cambron_ewma(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame,
    k: PositiveFloat = 3.0,
    lam: OpenFraction = 0.3,
    groups: Groups = "fleet",
    feature: str = "Values",
) -> pd.DataFrame:
    """EWMA chart of each unit against the average of the other units (Cambron et al. 2018), deficit side.

    d_t,i = y_t,i / mean_{j != i} y_t,j - 1 (the relative difference to the average of the others); the reference
    period is the history: m_i = mean of d over it, sigma_i = its standard deviation. EWMA z_t = lam (d_t - m_i) +
    (1 - lam) z_{t-1} (z_0 = 0, run through the history for warm-up; NaN days hold z), alarm when
    z_t < -k sigma_i sqrt(lam / (2 - lam)) (the chart's asymptotic limit; k = 3, lam = 0.3 as published).
    Deviations: the paper's signal is a generator temperature difference (average minus unit), here it is the daily
    yield ratio (the difference would scale with season and wind); one-sided (deficit); the history is the reference
    year, assumed fault-free as in the paper, with no cleaning; units with fewer than 30 valid history days never
    alarm; days where the others' mean is not positive are NaN.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames (history strictly before the monitored days).
        k:
            limit width in sigma.
        lam:
            EWMA weight.
        groups, feature:
            the others are the unit's group (default the whole farm, as in the paper) of ``feature``.

    Returns
        -------
        pd.DataFrame, monitored days x unit, bool alarm state.
    """
    stat = cambron_statistic(X_history, X_monitor, lam, groups, feature)
    return stat.gt(k) & stat.notna()


# ─── Papatheou 2015 ───────────────────────────────────────────────────────────────────────────────────────────


def _papatheou_deficit(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, groups: Groups, feature: str
) -> tuple[np.ndarray, np.ndarray]:
    """(relative deficit on every row, fitted-unit flag): OLS on the history, history rows first."""
    full = pd.concat([X_history, X_monitor])
    y = full.xs(feature, level=0, axis=1).astype(float)
    others = _others_mean(y, _peer_groups(y.columns, groups))
    h = len(X_history)
    yv, ov = y.to_numpy(dtype=float), others.to_numpy(dtype=float)
    deficit = np.full(yv.shape, np.nan)
    fitted = np.zeros(yv.shape[1], dtype=bool)
    for i in range(yv.shape[1]):
        ok = ~np.isnan(yv[:h, i]) & ~np.isnan(ov[:h, i]) & (ov[:h, i] > 0)
        if ok.sum() < 30:
            continue
        slope, intercept = np.polyfit(ov[:h, i][ok], yv[:h, i][ok], 1)
        pred = intercept + slope * ov[:, i]
        with np.errstate(invalid="ignore", divide="ignore"):
            d = -(yv[:, i] - pred) / pred
        d[~(pred > 0)] = np.nan
        deficit[:, i] = d
        fitted[i] = True
    return deficit, fitted


@validated
def papatheou_deficit(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame, groups: Groups = "fleet", feature: str = "Values"
) -> pd.DataFrame:
    """Relative deficit -(y - yhat) / yhat of each unit against its regression on the other units (the continuous
    statistic of ``papatheou_evs``), monitored days x unit; NaN for units with fewer than 30 valid history days.

    Parameters
        ----------
        X_history, X_monitor, groups, feature:
            as ``papatheou_evs``.

    Returns
        -------
        pd.DataFrame, monitored days x unit, float.
    """
    deficit, _ = _papatheou_deficit(X_history, X_monitor, groups, feature)
    cols = X_monitor.xs(feature, level=0, axis=1).columns
    return pd.DataFrame(deficit[len(X_history) :], index=X_monitor.index, columns=cols)


@validated
def papatheou_evs(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame,
    alpha: OpenFraction = 0.01,
    block: PositiveInt = 7,
    groups: Groups = "fleet",
    feature: str = "Values",
) -> pd.DataFrame:
    """Each unit predicted from the other units, residual limit from extreme-value statistics (Papatheou et al. 2015).

    Per unit: ordinary least squares of y_i on the mean of the other units on the history days (the population
    power-curve idea reduced to one regressor: the others' mean output), relative residual e_t = (y_t - yhat_t) /
    yhat_t. The limit is the extreme-value limit of the deficit -e: a generalised extreme value (GEV) fitted by
    maximum likelihood to the history's block maxima (blocks of ``block`` days) and evaluated at the block level
    (1 - alpha)^block, so that a fault-free day exceeds it with probability alpha (``alpha`` = 0.01 is the paper's 99 %
    confidence). Alarm when -e_t exceeds the limit.
    Deviations: the paper fits the extreme-value distribution by differential evolution on SCADA power-curve
    residuals; here scipy's GEV maximum likelihood on daily block maxima (Gumbel when fewer than 8 blocks or the fit
    fails); the regression uses the mean of the others, not a power-curve model; one-sided; the relative residual
    replaces the absolute one (the daily scale changes with the season); no moving-window averaging of the residual;
    units with fewer than 30 valid history days never alarm.

    Parameters
        ----------
        X_history, X_monitor:
            fleet frames.
        alpha:
            per-day exceedance probability of the limit (1 - confidence).
        block:
            block length (days) of the maxima.
        groups, feature:
            the others are the unit's group of ``feature``.

    Returns
        -------
        pd.DataFrame, monitored days x unit, bool alarm state (an alarm day = residual beyond the limit).
    """
    deficit, fitted = _papatheou_deficit(X_history, X_monitor, groups, feature)
    h = len(X_history)
    out = np.zeros(deficit.shape, dtype=bool)
    level = (1.0 - alpha) ** block
    for i in np.flatnonzero(fitted):
        dh = deficit[:h, i]
        nb = h // block
        chunks = [dh[j * block : (j + 1) * block] for j in range(nb)]
        maxima = np.array([np.nanmax(c) for c in chunks if np.isfinite(c).any()])
        if len(maxima) < 3:
            continue
        try:
            if len(maxima) < 8:
                raise ValueError("too few blocks")
            c, loc, scale = stats.genextreme.fit(maxima)
            limit = float(stats.genextreme.ppf(level, c, loc, scale))
        except Exception:  # noqa: BLE001
            loc, scale = stats.gumbel_r.fit(maxima)
            limit = float(stats.gumbel_r.ppf(level, loc, scale))
        if not np.isfinite(limit):
            continue
        out[:, i] = np.nan_to_num(deficit[:, i], nan=-np.inf) > limit
    return pd.DataFrame(out[h:], index=X_monitor.index, columns=X_monitor.xs(feature, level=0, axis=1).columns)


# ─── Ali 2026 (anomaly4.py at c3c128a) ────────────────────────────────────────────────────────────────────────

ALI_EPS = 0.02
ALI_DAMP = 0.02
ALI_KMIN = 0.05
ALI_W = 60
ALI_NREP = 6
ALI_MIN_HISTORY = 20
ALI_SILENT_SCORE = 1e3


def _ali_robust_z(x: np.ndarray, masked: bool, zmask: float) -> np.ndarray:
    """``robust_z`` of anomaly4.py (CALW = 0): z = -(x - median) / (1.4826 MAD + DAMP) over the last W retained values,
    needs 20 retained values; a masked series does not retain values with z > zmask."""
    z = np.full(len(x), np.nan)
    kept: list[float] = []
    for i, v in enumerate(x):
        if len(kept) >= ALI_MIN_HISTORY:
            hv = np.asarray(kept[-ALI_W:])
            med = np.median(hv)
            mad = np.median(np.abs(hv - med))
            if not np.isnan(v):
                z[i] = -(v - med) / (1.4826 * mad + ALI_DAMP)
        if np.isnan(v):
            continue
        if masked and not np.isnan(z[i]) and z[i] > zmask:
            continue
        kept.append(float(v))
    return z


@validated
def ali_peer_scores(
    E: pd.DataFrame,
    n_history: PositiveInt,
    csd: pd.Series | None = None,
    masked: bool = True,
    mask_quantile: OpenFraction = 0.99,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily peer-index score of Ali 2026 on a day x unit matrix of normalised daily energy ``E`` (port of ``table`` /
    ``robust_z`` / ``scores`` of ``anomaly4.py`` at commit c3c128a, MIT licence; the paper itself is UNVERIFIED).

    k = E / csd (clear-sky daily sum; ``csd`` None = 1), kmed = median of k over the OTHER units of the day
    (leave-one-out, whole fleet), score s = robust causal z of log((k + 0.02) / (kmed + 0.02)) over the last W = 60
    retained days of the unit (median, 1.4826 MAD + 0.02, needs 20; sign so that a deficit is positive). Masked mode:
    a day with s above ``zmask`` is not learned; zmask = ``mask_quantile`` quantile of the UNMASKED scores over the
    first ``n_history`` days on assessable unit-days (peers valid >= NREP = 6 and kmed >= 0.05), as in the code where
    it is the quantile over the whole series. Silent-day rule: E missing, kmed >= 0.05, valid others >= 0.5 x
    (units - 1) and >= 6 gives the score 1e3 (always an alarm). Unit rows before the unit's first and after its last
    valid day are dropped. Deviation from the code: the mask threshold uses the history rows only (causal for the
    monitored days), the code uses the whole series in-sample. Returns (score, assessable) day x unit frames;
    assessable = peers valid >= 6 and kmed >= 0.05 (the code's ``fleet_ok``).

    Parameters
        ----------
        E:
            day x unit normalised energy (NaN = no report).
        n_history:
            number of leading rows used for the mask threshold (and by ``ali_peer_alarms`` for the alarm threshold).
        csd:
            clear-sky daily sum per day (aligned to ``E.index``), or None.
        masked:
            masked (proposed) or unmasked score.
        mask_quantile:
            quantile of the unmasked scores that defines the masking cut.

    Returns
        -------
        (score, assessable), both day x unit.
    """
    e = E.to_numpy(dtype=float)
    scale = np.ones(len(E)) if csd is None else csd.reindex(E.index).to_numpy(dtype=float)
    k = e / scale[:, None]
    first = np.array([np.flatnonzero(~np.isnan(e[:, j]))[:1].tolist() or [len(e)] for j in range(e.shape[1])]).ravel()
    last = np.array([np.flatnonzero(~np.isnan(e[:, j]))[-1:].tolist() or [-1] for j in range(e.shape[1])]).ravel()
    day = np.arange(len(e))[:, None]
    inside = (day >= first[None, :]) & (day <= last[None, :])
    kin = np.where(inside, k, np.nan)  # frame of k restricted to each unit's reporting span
    nvalid = np.sum(~np.isnan(kin), axis=1)
    kmed = np.full(k.shape, np.nan)
    nrep = np.zeros(k.shape)
    for j in range(k.shape[1]):
        others = np.delete(kin, j, axis=1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kmed[:, j] = np.nanmedian(others, axis=1)
        nrep[:, j] = np.sum(~np.isnan(others), axis=1)
    lr = np.log((kin + ALI_EPS) / (kmed + ALI_EPS))
    fleet_ok = inside & (kmed >= ALI_KMIN) & (nrep >= ALI_NREP)
    unmasked = np.column_stack([_ali_robust_z(lr[:, j], False, 1e9) for j in range(k.shape[1])])
    base = fleet_ok[:n_history] & ~np.isnan(e[:n_history])
    vals = unmasked[:n_history][base & ~np.isnan(unmasked[:n_history])]
    zmask = float(np.quantile(vals, mask_quantile)) if len(vals) else 1e9
    score = np.column_stack([_ali_robust_z(lr[:, j], True, zmask) for j in range(k.shape[1])]) if masked else unmasked
    silent = inside & np.isnan(e) & (kmed >= ALI_KMIN) & (nrep >= 0.5 * (nvalid[:, None] - 1)) & (nrep >= ALI_NREP)
    score = np.where(silent, ALI_SILENT_SCORE, score)
    return (
        pd.DataFrame(score, index=E.index, columns=E.columns),
        pd.DataFrame(fleet_ok, index=E.index, columns=E.columns),
    )


@validated
def ali_peer_alarms(
    score: pd.DataFrame, assessable: pd.DataFrame, n_history: PositiveInt, alpha: OpenFraction = 0.01
) -> pd.DataFrame:
    """Alarm days of the peer index at the budget ``alpha`` of days (the paper's 1 % design budget is alpha = 0.01).

    The threshold is the (1 - alpha) quantile of the score on assessable, reporting unit-days of the first
    ``n_history`` rows (the code: the 99th percentile over the whole series, in-sample; this is the history-only,
    causal reading). Alarm = score > threshold (a silent day always alarms). Alarm state = the day's flag
    (n = 1, off 1: the downstream ticket logic merges consecutive days).

    Parameters
        ----------
        score, assessable:
            output of ``ali_peer_scores``.
        n_history:
            history rows.
        alpha:
            share of assessable history unit-days above the threshold.

    Returns
        -------
        pd.DataFrame, monitored days (rows after ``n_history``) x unit, bool.
    """
    s = score.to_numpy(dtype=float)
    ok = assessable.to_numpy()[:n_history] & ~np.isnan(s[:n_history]) & (s[:n_history] < ALI_SILENT_SCORE)
    vals = s[:n_history][ok]
    thr = float(np.quantile(vals, 1.0 - alpha)) if len(vals) else np.inf
    return pd.DataFrame(
        np.nan_to_num(s[n_history:], nan=-np.inf) > thr, index=score.index[n_history:], columns=score.columns
    )


# ─── Zhao 2019 ────────────────────────────────────────────────────────────────────────────────────────────────


@validated
def zhao_outside(
    X: pd.DataFrame,
    groups: Groups = "fleet",
    feature: str = "Values",
    max_components: PositiveInt = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Per day and peer group: is the unit outside the highest-mean GMM component (Zhao et al. 2019, local stage)?

    At each day a 1-D Gaussian mixture of the group's relative yields y / group median (components 1..``max_components``
    by BIC) is fitted; the normal component is the one with the highest mean (faults lower the current), a unit is
    outside it when its most probable component is another one. Days where fewer than 3 units of the group report
    are NaN. Deviations: one value per unit and day (daily energy), not the 1-min currents of the paper; groups are
    ``groups`` (the paper uses combiner boxes); the paper fits a GMM per timestamp, here per day.

    Parameters
        ----------
        X:
            fleet frame (history and monitored rows).
        groups, feature:
            peer groups and feature level.
        max_components, random_state:
            GMM order and seed.

    Returns
        -------
        pd.DataFrame, day x unit, float (1 = outside, 0 = inside, NaN = not assessed).
    """
    y = X.xs(feature, level=0, axis=1).astype(float)
    group_of = _peer_groups(y.columns, groups).to_numpy()
    values = y.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for g in np.unique(group_of):
        cols = np.flatnonzero(group_of == g)
        block = values[:, cols]
        for t in range(len(block)):
            row = block[t]
            valid = ~np.isnan(row)
            if valid.sum() < 3:
                continue
            m = np.median(row[valid])
            if not m > 0:
                continue
            v = (row[valid] / m).reshape(-1, 1)
            orders = range(1, min(max_components, len(np.unique(v))) + 1)
            gmms = [GaussianMixture(n, random_state=random_state).fit(v) for n in orders]
            gmm = min(gmms, key=lambda gm: gm.bic(v))
            ref = int(np.argmax(gmm.means_.ravel()))
            lab = gmm.predict_proba(v).argmax(axis=1)
            res = np.full(len(row), np.nan)
            res[valid] = (lab != ref).astype(float)
            out[t, cols] = res
    return pd.DataFrame(out, index=y.index, columns=y.columns)


@validated
def zhao_daily_report(
    outside: pd.DataFrame, window: PositiveInt = 30, n_clusters: PositiveInt = 20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily list of anomalous units: trailing Local Anomaly Index and the knee rule (Zhao et al. 2019, global stage).

    LAI_i(t) = share of the unit's assessed days in the trailing ``window`` days (day t included) on which it was
    outside the normal component. On each day K-means (K = ``n_clusters`` = 20, fewer if there are fewer distinct
    LAI values) clusters the units' LAI, the centroids are sorted in descending order and the knee is the first
    positive local maximum of their second-order difference (as ``baselines.zhao2019``); units in clusters with a
    centroid above the knee centroid are on the day's list. A day on which all LAI are equal lists nobody.
    Deviations: the paper builds the list once per day from 1-min data over a window not stated here; the trailing
    window is 30 days (the history length of the jam statistics); K-means seed fixed.

    Parameters
        ----------
        outside:
            output of ``zhao_outside``.
        window:
            trailing window (days).
        n_clusters:
            K of the K-means.
        random_state:
            seed.

    Returns
        -------
        (flagged, lai): day x unit frames (bool, float).
    """
    o = outside.to_numpy(dtype=float)
    lai = np.full(o.shape, np.nan)
    for t in range(len(o)):
        w = o[max(0, t - window + 1) : t + 1]
        cnt = np.sum(~np.isnan(w), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            lai[t] = np.where(cnt > 0, np.nansum(w, axis=0) / cnt, np.nan)
    flagged = np.zeros(o.shape, dtype=bool)
    for t in range(len(lai)):
        v = lai[t]
        ok = ~np.isnan(v)
        if ok.sum() < 3 or len(np.unique(v[ok])) < 2:
            continue
        x = v[ok].reshape(-1, 1)
        kk = min(n_clusters, len(np.unique(x)))
        km = KMeans(kk, n_init=3, random_state=random_state).fit(x)
        cent = km.cluster_centers_.ravel()
        order = np.argsort(-cent)
        sc = cent[order]
        if len(sc) < 3:
            knee = sc[-1]
        else:
            dd = np.diff(sc, n=2)
            pos = np.flatnonzero(dd > 0)
            knee = sc[pos[0] + 1] if len(pos) else sc[-1]
        flag = np.zeros(len(v), dtype=bool)
        flag[ok] = km.cluster_centers_.ravel()[km.labels_] > knee
        flagged[t] = flag
    return (pd.DataFrame(flagged, index=outside.index, columns=outside.columns),
            pd.DataFrame(lai, index=outside.index, columns=outside.columns))  # fmt: skip


# ─── Scorers of the competitors' own metrics ──────────────────────────────────────────────────────────────────


@validated
def top_k_accuracy(score: pd.DataFrame, positive: pd.DataFrame, k: PositiveInt) -> tuple[float, int]:
    """Top-k accuracy of a daily report (Zhao et al. 2019, eq. 7): on each day the k highest-scored units are the
    report; the accuracy is the share of reported units that are truly anomalous, averaged over the days with at
    least one anomalous unit (and at least k scored units). Returns (accuracy, number of days).

    Parameters
        ----------
        score:
            day x unit, higher = more anomalous (NaN = not scored).
        positive:
            day x unit bool ground truth (an episode covers the unit-day).
        k:
            report length.

    Returns
        -------
        (mean top-k accuracy, days used); (nan, 0) if no day qualifies.
    """
    s = score.to_numpy(dtype=float)
    p = positive.reindex(index=score.index, columns=score.columns).to_numpy(dtype=bool)
    accs = []
    for t in range(len(s)):
        ok = ~np.isnan(s[t])
        if ok.sum() < k or not p[t][ok].any():
            continue
        idx = np.flatnonzero(ok)
        top = idx[np.argsort(-s[t][idx], kind="stable")[:k]]
        accs.append(p[t][top].mean())
    return (float(np.mean(accs)) if accs else float("nan"), len(accs))


@validated
def horizon_prf(
    alarms: pd.DataFrame, episodes: pd.DataFrame, horizon: PositiveInt, observed: pd.DataFrame | None = None
) -> dict[str, float]:
    """Unit-day precision, recall and false-positive rate at a prediction horizon (Gabel et al. 2012, transferred).

    An alarm on unit-day (t, i) is a hit if an episode of unit i starts in (t, t + horizon] and a false positive if
    it does not and the unit is not inside an episode on t. Precision = hits / (hits + false positives). Recall =
    share of episode onsets (after the first row) preceded, within the ``horizon`` days before the onset, by an alarm
    of the unit (Gabel's machine-level recall: the failing machine was flagged ahead of time). FPR = false
    positives / unit-days outside episodes with no onset in the next ``horizon`` days (the machine-level FPR of
    healthy machines). Deviations: Gabel flags machines per service and day with a bound, here the daily alarm
    state of the method under test; the episodes are our labelled stops, not logged service failures.

    Parameters
        ----------
        alarms:
            day x unit bool alarm state.
        episodes:
            frame with columns unit, onset, end.
        horizon:
            days.
        observed:
            optional day x unit bool: unit-days that count (default all).

    Returns
        -------
        dict precision, recall, fpr, n_hit, n_fp, n_onsets.
    """
    a = alarms.to_numpy(dtype=bool)
    idx = alarms.index
    cols = {c: j for j, c in enumerate(alarms.columns)}
    obs = (
        np.ones(a.shape, dtype=bool)
        if observed is None
        else observed.reindex(index=idx, columns=alarms.columns).fillna(False).to_numpy(dtype=bool)
    )  # noqa: E501
    inside = np.zeros(a.shape, dtype=bool)
    ahead = np.zeros(a.shape, dtype=bool)
    onsets = []
    for u, on, en in episodes[["unit", "onset", "end"]].itertuples(index=False):
        if u not in cols:
            continue
        j = cols[u]
        i0, i1 = idx.searchsorted(on), idx.searchsorted(en, side="right")
        inside[i0:i1, j] = True
        lo = max(0, i0 - horizon)
        ahead[lo:i0, j] = True
        if on >= idx[0] and i0 < len(idx) and idx[i0] <= en:
            onsets.append((j, i0))
    scored = obs & ~inside
    hit = a & scored & ahead
    fp = a & scored & ~ahead
    healthy = scored & ~ahead
    n_hit, n_fp = int(hit.sum()), int(fp.sum())
    det = 0
    for j, i0 in onsets:
        det += int(a[max(0, i0 - horizon) : i0, j].any())
    return {
        "precision": n_hit / (n_hit + n_fp) if n_hit + n_fp else float("nan"),
        "recall": det / len(onsets) if onsets else float("nan"),
        "fpr": n_fp / int(healthy.sum()) if healthy.sum() else float("nan"),
        "n_hit": float(n_hit), "n_fp": float(n_fp), "n_onsets": float(len(onsets)),
    }  # fmt: skip


@validated
def nmdd(delays: list[int], lengths: list[int]) -> float:
    """Normalised mean detection delay (our reading of Farouq et al. 2022, Sec. 3.7): the mean over labelled episodes
    of min(delay, length) / length, a missed episode (delay < 0) counting 1. Farouq normalise the delay by the target
    interval; the paper's exact normalisation was not extractable, so this is a documented reading (0 = alarm at the
    onset, 1 = never or at the end).

    Parameters
        ----------
        delays:
            days from onset to the first alarm (-1 = missed).
        lengths:
            episode lengths in days (>= 1).

    Returns
        -------
        float in [0, 1]; nan for no episode.
    """
    if not delays:
        return float("nan")
    d = np.asarray(delays, dtype=float)
    n = np.maximum(np.asarray(lengths, dtype=float), 1.0)
    return float(np.mean(np.where(d < 0, 1.0, np.minimum(d, n) / n)))


@validated
def cumulative_false_curve(
    false_by_month: Annotated[list[int], Field(min_length=1)],
    unit_years_by_month: Annotated[list[float], Field(min_length=1)],
    eps: PositiveFloat,
) -> dict[str, float]:
    """Cumulative false alarms against the calibrated line eps x t (Farouq et al. 2022, Fig. 12), pooled over the units.

    t is the cumulative exposure in unit-years; the line is eps x t. Returns the final ratio (cumulative false /
    line), the largest ratio over the months with line >= 1, and the share of months above the line.

    Parameters
        ----------
        false_by_month, unit_years_by_month:
            monthly false openings and exposure (as ``jam_core.score_tickets(full=True)``).
        eps:
            target false alarms per unit-year.

    Returns
        -------
        dict final_ratio, max_ratio, share_months_above.
    """
    f = np.cumsum(np.asarray(false_by_month, dtype=float))
    line = eps * np.cumsum(np.asarray(unit_years_by_month, dtype=float))
    ratio = f / np.maximum(line, _EPS)
    use = line >= 1.0
    return {
        "final_ratio": float(ratio[-1]),
        "max_ratio": float(ratio[use].max()) if use.any() else float("nan"),
        "share_months_above": float((f > line).mean()),
    }
