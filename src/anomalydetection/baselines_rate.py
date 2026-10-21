"""Published alarm-rate methods in their own form, on a plug-in score and the controller's ticket logic.

Closest prior art of ``controller.ticket_controller`` outside online conformal prediction (``controller.aci`` and
``controller.conformal_pid`` cover that). Each takes the same score matrix z (time x unit, LOWER = worse, NaN =
hold), the same budget B (r* = B / (100 DAYS_PER_MONTH) per unit-day) and the same ticket logic (on-delay ``n``,
off-delay ``off_delay``, NaN hold, never blocked; ``controller._tickets``); they differ only in how the cut is
chosen. Equation numbers refer to the papers; "Deviation" marks every place where our setting forces a change.

- ``shin_cfar``: Shin2020RobustControlCFAR, PID feedback of the detection threshold on the estimated clutter
  measurement density (CMD), eqs. (16), (17), (28), (36), with the paper's deadband.
- ``acas_pvalues`` / ``martinez_gil``: MartinezGil2026AdaptiveConformalAD, W1-ACAS (Algorithm 1, eqs. (6),
  (12)-(14)): per-stream weighted conformal p-values whose weights are learned online, alarm when beta < alpha
  (Prop. 4.1); run per unit, as published.
- ``farouq_pvalues`` / ``farouq_conformal``: Farouq2022ConformalFleet, the SL-CAD conformal p-value of a unit's peer
  deviation against the unit's OWN sliding past (thesis Ch. 8, eqs. (8.4), (8.11)-(8.12)), alarm when p <= epsilon.
- ``bridges_threshold``: Bridges2017ThresholdEnsembles, a priori p-value threshold for a total alert volume over
  an ensemble of detectors, beta_k = r / r_k (Sec. II-D, from Thm. II.4); open loop.

Farouq 2022 (ESWA 201:116864) was read through the first author's thesis (Halmstad Univ. Dissertations 84, Ch. 8,
diva2:1634156), where the paper is "Accepted"; see ``research/literature/08d_conformal_prior_art.md`` section 3.

Sources: Shin & Choi, Sensors 20(14):3904 (2020), CC BY 4.0, full text via Europe PMC PMC7412031; Martinez Gil et
al., arXiv 2604.20122 (ICLR 2026); Bridges, Jamieson & Reed, arXiv 1710.09422 (IEEE BigData 2017).
"""

import math
from collections import deque
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, PositiveInt
from scipy.special import ndtri

from anomalydetection._validation import OpenFraction, validated
from anomalydetection.controller import (
    ControllerResult,
    _baseline,
    _check_scores,
    _gaussian_cut,
    _tickets,
    gaussian_cut,
    target_rate,
)


def _level(budget: float, target: float | None) -> float:
    level = target_rate(budget) if target is None else target
    if not 0 < level < 1:
        raise ValueError("the target level must be in (0, 1)")
    return level


# ─── Shin & Choi (2020): robust PID control of the CFAR threshold ─────────────


@validated
def shin_cfar(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    gain_k: PositiveFloat = 5.0,
    k_p: PositiveFloat = 15.0,
    k_i: PositiveFloat = 0.15,
    gamma: PositiveFloat = 1.0,
    dt: PositiveFloat = 0.002,
    window: PositiveInt = 25,
    deadband: Annotated[float, Field(ge=0)] = 0.2,
    k0: float | None = None,
    target: OpenFraction | None = None,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Shin & Choi (2020): additive threshold T_C from a robust (inverse-optimal H-infinity) PID on the CMD error.

    Published scheme (their Fig. 4, Sec. 3). The CFAR process detects with the ideal threshold T_I plus an additive
    T_C; the CMD estimate rho_E is the mean detection density over the last N epochs (eqs. (16), (17)), the error
    is e = rho_D - rho_E (eq. (28)) and the robust PID control input is (eq. (36))

        u = -(K + 1 / gamma^2) (de/dt + K_P e + K_I int e dt),

    with the paper's gains K = 5, K_P = 15, K_I = 0.15, gamma = 1, N = 25 and its constraint "the CFAR constant is
    maintained at the last tuned level if the error of the CMD stays within +-(P_FA,D / 5)" (``deadband`` = 1/5).
    Here: one epoch = one day, the CFAR cells are the units, a detection is a unit-day with z < -k_t, so
    rho_M,t = exceedances_t / N_t; rho_D = ``target`` (default r*, as their rho_D = P_FA,D); T_I = ``k0`` (default
    ``gaussian_cut``); k_{t+1} = T_I + T_C,t+1 with T_C = u (raised threshold when rho_E > rho_D). Discretisation:
    int e dt = sum e_t dt, de/dt = (e_t - e_{t-1}) / dt (0 on the first step), dt = 2 ms (their simulation step).
    NaN-only days hold every state. Inside the deadband T_C is held and the integral keeps accumulating (the paper
    does not say; flagged).

    Deviations: (i) eq. (16) subtracts the expected target-originated detections, P_D P_G times the probability
    of target existence from their IPDA tracker; we have no tracker and no labels, so that term is 0 and every
    exceedance counts as clutter (the label-free premise); (ii) the gains and dt are the radar's (threshold in dB
    of the CFAR constant, 2-ms epochs, CMD near 5e-3) and carry over only as defaults; (iii) the robust-stability
    region of eq. (35) (ranges of a31..a33) is not checked for our plant.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        gain_k, k_p, k_i, gamma:
            K, K_P, K_I and the L2 gain of eq. (36).
        dt:
            epoch length of the discretisation.
        window:
            N, epochs in the CMD estimate.
        deadband:
            hold T_C while |e| <= deadband * rho_D.
        k0:
            T_I, the ideal (initial) cut; None = gaussian_cut(budget).
        target:
            rho_D, the desired exceedance density; None = r*.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "rho_e" (estimate used to set that day's cut) and "t_c".
    """
    _check_scores(z, None)
    rho_d = _level(budget, target)
    base = gaussian_cut(budget) if k0 is None else k0
    dens: deque[float] = deque(maxlen=window)
    state = {"t_c": 0.0, "i": 0.0, "e": math.nan, "rho": math.nan}
    extras: dict[str, list[float]] = {"rho_e": [], "t_c": []}

    def update(n_exc: int, n_valid: int, _worst: float) -> float:
        extras["rho_e"].append(state["rho"])
        extras["t_c"].append(state["t_c"])
        if n_valid:
            dens.append(n_exc / n_valid)
            state["rho"] = float(np.mean(dens))
            e = rho_d - state["rho"]
            state["i"] += e * dt
            de = 0.0 if math.isnan(state["e"]) else (e - state["e"]) / dt
            state["e"] = e
            if abs(e) > deadband * rho_d:
                state["t_c"] = -(gain_k + 1 / gamma**2) * (de + k_p * e + k_i * state["i"])
        return base + state["t_c"]

    out, rec = _tickets(z.to_numpy(dtype=float), base, n, off_delay, update)
    return _baseline("shin_cfar", z, budget, out, rec, extras, k_end=base + state["t_c"])


# ─── Martinez Gil et al. (2026): W1-ACAS per stream ───────────────────────────


def _project(w: np.ndarray, floor: float) -> np.ndarray:
    """Euclidean projection onto {w in [0, 1]^n : sum w >= floor} (clip, else shift by tau > 0 and clip)."""
    v = np.clip(w, 0.0, 1.0)
    if v.sum() >= floor:
        return v
    lo, hi = 0.0, 1.0 - float(w.min())
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.clip(w + mid, 0.0, 1.0).sum() < floor else (lo, mid)
    return np.clip(w + hi, 0.0, 1.0)


def _w1_grad_beta(beta: np.ndarray) -> np.ndarray:
    """dW1/dbeta_i of eq. (11) (eq. (13)): -1/nb below the rank bucket, 2 beta - (2r - 1)/nb inside, +1/nb above."""
    nb = len(beta)
    rank = np.empty(nb)
    rank[np.argsort(beta, kind="stable")] = np.arange(1, nb + 1)
    lo, hi = (rank - 1) / nb, rank / nb
    return np.where(beta < lo, -1 / nb, np.where(beta > hi, 1 / nb, 2 * beta - (2 * rank - 1) / nb))


def _acas_stream(scores: np.ndarray, start: int, n_c: int, n_past: int, batch: int, lr: float) -> np.ndarray:
    """W1-ACAS (Algorithm 1) on one stream of nonconformity scores (high = anomalous); beta for rows >= start."""
    w = (np.arange(1, n_past + 1) <= n_c).astype(float)  # w_k: weight of lag k (k = 1 most recent)
    beta_out = np.full(len(scores), np.nan)
    betas: list[float] = []
    jac: list[np.ndarray] = []
    for t in range(max(n_c, 1), len(scores)):
        past = scores[max(0, t - n_past) : t][::-1]  # lag 1, 2, ...
        w_hat = w[: len(past)]
        total = float(w_hat.sum()) + 1
        ge = past >= scores[t]
        beta = (1 + float(w_hat[ge].sum())) / total  # eq. (6) with the weighted measure of eq. (3)
        if t >= start:
            beta_out[t] = beta
        row = np.zeros(n_past)
        row[: len(past)] = (ge.astype(float) - beta) / total  # eq. (14)
        betas.append(beta)
        jac.append(row)
        if len(betas) == batch:  # eq. (12): projected gradient step on the batch's W1
            grad = _w1_grad_beta(np.array(betas)) @ np.vstack(jac)
            w = _project(w - lr * grad, n_c)
            betas, jac = [], []
    return beta_out


@validated
def acas_pvalues(
    z: pd.DataFrame,
    *,
    warm_history: pd.DataFrame | None = None,
    alpha_c: OpenFraction = 0.01,
    n_past: PositiveInt | None = None,
    batch: PositiveInt = 10,
    lr: PositiveFloat = 0.001,
) -> pd.DataFrame:
    """Return W1-ACAS p-values beta (time x unit, NaN where none) of the nonconformity score s = -z, per unit.

    Algorithm 1 of Martinez Gil et al. (2026), per unit on its valid scores in time order (history rows of
    ``warm_history`` first, used as past scores only): n_c = ceil(1 / alpha_c - 1) past scores are needed;
    weights w_k (lag k <= ``n_past``) start at 1[k <= n_c]; beta = (1 + sum_{s_i >= S} w_i) / (|w| + 1) (eq. (6)
    with the weighted conformal measure of eq. (3)); after every ``batch`` = n_b p-values, w <- projection onto
    {w in [0, 1], |w| >= n_c} of w - lr grad W1 (eqs. (12)-(14), W1 to the uniform over the batch's p-values).
    Their experiments use alpha_c = 0.01, n_b = 10, lr = 0.001 (with ADAM).

    Deviations: (i) the score is our plug-in statistic, not a foundation-model forecast error, so there is one
    "horizon" (no median over D horizons, eq. (15)); (ii) plain projected gradient (eq. (12)) instead of their ADAM;
    (iii) ties: eq. (6) counts past scores equal to S in the tail (we follow it), while Algorithm 1 writes the
    strict count 1[S < s]; eq. (7)'s index convention is inconsistent with (6) and (14), we use (6) and (14);
    (iv) eq. (13) as derived from eq. (11): inside its bucket the derivative is 2 beta - (2r - 1)/n_b;
    (v) ``n_past`` (unstated in the paper) defaults to 2 n_c.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = no value.
        warm_history:
            history scores of the same units (past scores only).
        alpha_c:
            critical false-alarm rate; p-values below 1 / (|w| + 1) are unattainable.
        n_past:
            maximum number of past scores per unit.
        batch, lr:
            n_b and gamma of eq. (12).

    Returns
        -------
        pd.DataFrame of beta in (0, 1], like ``z``.
    """
    _check_scores(z, warm_history)
    n_c = math.ceil(1 / alpha_c - 1)
    n_max = 2 * n_c if n_past is None else n_past
    hist = None if warm_history is None else warm_history.to_numpy(dtype=float)
    values = z.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for i in range(values.shape[1]):
        h = np.empty(0) if hist is None else hist[:, i][~np.isnan(hist[:, i])]
        rows = np.flatnonzero(~np.isnan(values[:, i]))
        beta = _acas_stream(np.r_[-h, -values[rows, i]], len(h), n_c, n_max, batch, lr)
        out[rows, i] = beta[len(h) :]
    return pd.DataFrame(out, index=z.index, columns=z.columns)


@validated
def martinez_gil(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    alpha: OpenFraction | None = None,
    alpha_c: OpenFraction | None = None,
    warm_history: pd.DataFrame | None = None,
    n_past: PositiveInt | None = None,
    batch: PositiveInt = 10,
    lr: PositiveFloat = 0.001,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Per-unit adaptive conformal false-alarm control (W1-ACAS), alarm when beta < alpha (their Prop. 4.1).

    ``alpha`` = the per-unit-day false-alarm level (default r*). The p-values are ``acas_pvalues``; the ticket
    logic runs on u = Phi^-1(beta) with the fixed cut -Phi^-1(alpha), so a unit-day exceeds exactly when
    beta < alpha. Deviation: the published alpha_c = 0.01 cannot resolve r* (about 0.0016 at B = 5), so
    ``alpha_c`` defaults to alpha: each unit then needs ceil(1 / alpha - 1) valid past days (about 600 at B = 5)
    before its first p-value, the price of a per-stream calibration without pooling.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        alpha, alpha_c:
            alarm level and critical rate (above).
        warm_history, n_past, batch, lr:
            ``acas_pvalues`` settings.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "n_pvalues" (units with a p-value that day).
    """
    level = _level(budget, alpha)
    beta = acas_pvalues(
        z, warm_history=warm_history, alpha_c=level if alpha_c is None else alpha_c, n_past=n_past, batch=batch,
        lr=lr,
    )  # fmt: skip
    u = ndtri(beta.to_numpy())
    cut = _gaussian_cut(level)
    out, rec = _tickets(u, cut, n, off_delay, lambda *_: cut)
    extras = {"n_pvalues": beta.notna().sum(axis=1).to_numpy(dtype=float)}
    return _baseline("martinez_gil", z, budget, out, rec, extras, k_end=cut)


# ─── Bridges et al. (2017): a priori thresholds for a total alert volume ──────


def _expanding_fit(values: np.ndarray, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Per unit: mean and std (MLE) of all previous valid values (NaN before ``min_obs`` of them)."""
    mu = np.full(values.shape, np.nan)
    sd = np.full(values.shape, np.nan)
    for i in range(values.shape[1]):
        rows = np.flatnonzero(~np.isnan(values[:, i]))
        s = pd.Series(values[rows, i])
        mean = s.expanding(min_periods=min_obs).mean().shift(1)
        std = s.expanding(min_periods=min_obs).std(ddof=0).shift(1)
        mu[rows, i], sd[rows, i] = mean.to_numpy(), std.to_numpy()
    return mu, sd


@validated
def bridges_threshold(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    warm_history: pd.DataFrame | None = None,
    min_obs: PositiveInt = 30,
    two_sided: bool = False,
    rate_window: PositiveInt = 1,
    n: PositiveInt = 3,
    off_delay: PositiveInt = 7,
) -> ControllerResult:
    """Bridges et al. (2017): p-value threshold beta_k = r / r_k for a total alert volume, set a priori.

    Published rule (Sec. II-D, from the alert-rate regulation Thm. II.4: E[alerts] <= beta |S| for p-values of a
    model fit to the data): each detector scores an observation by its p-value under a model f_n fit to all
    previous observations, an alert is issued when p <= beta, and with r the operator's alert-rate bound and r_k
    the observed data rate of the k-th interval, beta_k = r / r_k. No feedback: the threshold depends only on the
    rates, not on the alerts.

    Here: one detector per unit (the ensemble), f_n = Gaussian (MLE) on the unit's previous valid scores (history
    rows of ``warm_history`` included; at least ``min_obs``); interval = one day, r = r* N (the fleet's budgeted
    alerts per day), r_k = mean count of scored units over the last ``rate_window`` days (that day included: the
    day's batch is known when it is scored), beta_k = min(1, r / r_k). The ticket logic runs on
    u = (z - mu_i) / sigma_i with the cut -Phi^-1(beta_k) (one-sided, the default) or -Phi^-1(beta_k / 2)
    (``two_sided``: Defn. II.1's density p-value 2 Phi(-|u|), of which only the deficit side alarms).

    Deviations: (i) one-sided by default, since only deficits open tickets (the published two-sided p-value spends
    half the volume on gains, which never become tickets); (ii) the model is refitted per day on all previous
    values (faults included), which Bridges et al. allow ("dynamic models"); (iii) the bound is per alert
    (unit-day exceedance), the ticket logic then turns alerts into fewer tickets.

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        warm_history:
            history scores of the same units (model fit only).
        min_obs:
            previous valid values needed for a unit's model.
        two_sided, rate_window:
            above.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "beta" (p-value threshold of the day).
    """
    _check_scores(z, warm_history)
    values = z.to_numpy(dtype=float)
    H = 0 if warm_history is None else len(warm_history)
    full = values if warm_history is None else np.vstack([warm_history.to_numpy(dtype=float), values])
    mu, sd = _expanding_fit(full, min_obs)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(sd[H:] > 0, (values - mu[H:]) / sd[H:], np.nan)
    counts = pd.Series((~np.isnan(u)).sum(axis=1).astype(float))
    rate = counts.rolling(rate_window, min_periods=1).mean().to_numpy()
    alerts_per_day = target_rate(budget) * values.shape[1]
    with np.errstate(divide="ignore"):
        beta = np.minimum(1.0, np.where(rate > 0, alerts_per_day / rate, 1.0))
    cuts = np.array([_gaussian_cut(b / 2 if two_sided else b) for b in beta])
    day = iter(range(1, len(cuts) + 1))

    def update(*_: float) -> float:
        t = next(day)
        return float(cuts[t]) if t < len(cuts) else float(cuts[-1])

    out, rec = _tickets(u, float(cuts[0]) if len(cuts) else math.inf, n, off_delay, update)
    return _baseline("bridges_threshold", z, budget, out, rec, {"beta": beta}, k_end=float(cuts[-1]))


# ─── Farouq et al. (2022): conformal p-value against the unit's own sliding past ─


@validated
def farouq_pvalues(
    z: pd.DataFrame,
    *,
    window: PositiveInt | None = None,
    warm_history: pd.DataFrame | None = None,
    min_past: PositiveInt = 30,
) -> pd.DataFrame:
    """Conformal p-value of each unit-day's score against that unit's own past scores (Farouq2022ConformalFleet).

    Published (thesis Ch. 8): the SL-CAD detector scores the peer residual z_hat_t = z_target,t - mean_i z_i,t, the
    target minus its sub-fleet (eq. (8.4), p. 71), and calibrates it TEMPORALLY on the target's own recent
    history: with nonconformity alpha_s the p-value is (eqs. (8.11)-(8.12), p. 72)

        p_t = #{s = t - n, ..., t : alpha_s >= alpha_t} / (n + 1),

    over a sliding window of the n most recent past values plus the current one (lazy-drifting ICAD windows,
    p. 71). The peer normalisation is concurrent and enters through the plug-in score z (a peer residual such as
    the ``leloux`` or ``daily_z`` statistic of ``controller.fleet_score``); the calibration set is the unit's own
    past, not the fleet.

    Here the nonconformity is alpha = -z (LOWER z = worse; one-sided, only deficits become tickets), per unit, and
    the window counts rows (days): the ``window`` most recent rows before t (``warm_history`` rows precede ``z``;
    None = every earlier row), only valid ones, plus the current day: p = #{valid past s in window: -z_s >= -z_t
    plus the current day itself} / (valid past in window + 1). Ties count as >= (the conservative side). The
    smallest attainable p is 1 / (valid past + 1): a level eps below it can never alarm, which is the method's own
    resolution limit.

    Deviations: (i) alpha is the scalar score, not a k-NN nonconformity measure ensemble merged by the 2 p_bar rule
    (eqs. (8.13)-(8.15)): one NCM, no ULEM / CEM; (ii) one-sided; (iii) the sub-fleet is the plug-in statistic's own
    (fleet or peer group), not the k nearest sub-fleet fixed on t = 1..m+n (eq. (8.2)); (iv) a day needs
    ``min_past`` valid past values in its window, otherwise its p-value is NaN (no alarm, state held).

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = no value.
        window:
            n, past rows in the sliding window (None = expanding).
        warm_history:
            score on earlier rows of the same units, the start of every unit's own past.
        min_past:
            valid past values needed for a p-value.

    Returns
        -------
        DataFrame like ``z``: p in (0, 1], NaN where z is NaN or the window is too short.
    """
    _check_scores(z, warm_history)
    values = z.to_numpy(dtype=float)
    H = 0 if warm_history is None else len(warm_history)
    full = values if warm_history is None else np.vstack([warm_history.to_numpy(dtype=float), values])
    alpha = -full
    valid = ~np.isnan(alpha)
    p = np.full(full.shape, np.nan)
    for t in range(H, len(full)):
        lo = 0 if window is None else max(0, t - window)
        if t == lo:
            continue
        past, ok = alpha[lo:t], valid[lo:t]
        n_past = ok.sum(axis=0)
        ge = (ok & (past >= alpha[t])).sum(axis=0)
        p[t] = np.where(valid[t] & (n_past >= min_past), (ge + 1) / (n_past + 1), np.nan)
    return pd.DataFrame(p[H:], index=z.index, columns=z.columns)


@validated
def farouq_conformal(
    z: pd.DataFrame,
    budget: PositiveFloat,
    *,
    window: PositiveInt | None = None,
    warm_history: pd.DataFrame | None = None,
    min_past: PositiveInt = 30,
    target: OpenFraction | None = None,
    n: PositiveInt = 1,
    off_delay: PositiveInt = 1,
) -> ControllerResult:
    """Farouq et al. (2022): alarm when the conformal p-value of the unit's score against its own past is <= epsilon.

    ``farouq_pvalues`` (eqs. (8.4), (8.11)-(8.12)) with the published fixed significance (their epsilon = 0.01,
    p. 75) replaced by the per-test level ``target`` (default r*, the budget per unit-day). Per-test alarms as
    published: ``n`` = 1, ``off_delay`` = 1 (no persistence rule; a run of consecutive alarm days is one opening in
    the ticket logic). Under exchangeability of the unit's own past the per-test error is <= epsilon (their validity
    argument); the thesis reports that the sliding windows lose it in deployment (``ULEM and SLEM do not appear to
    exhibit the property of a well-calibrated alarm rate``, p. 75).

    Parameters
        ----------
        z:
            time x unit score, lower = worse, NaN = hold.
        budget:
            B, tickets per 100 unit-months.
        window, warm_history, min_past:
            ``farouq_pvalues`` settings.
        target:
            per-test significance epsilon; None = r*.
        n, off_delay:
            on-delay and off-delay in valid days.

    Returns
        -------
        ControllerResult with daily "n_pvalues" (units with a p-value that day).
    """
    level = _level(budget, target)
    p = farouq_pvalues(z, window=window, warm_history=warm_history, min_past=min_past)
    u = np.where(p.to_numpy() <= level, -1.0, np.where(np.isnan(p.to_numpy()), np.nan, 1.0))
    out, rec = _tickets(u, 0.5, n, off_delay, lambda *_: 0.5)
    extras = {"n_pvalues": p.notna().sum(axis=1).to_numpy(dtype=float)}
    return _baseline("farouq_conformal", z, budget, out, rec, extras, k_end=0.5)
