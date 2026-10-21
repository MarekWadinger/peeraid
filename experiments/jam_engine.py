"""Adaptive model + fixed rule (``jam_*`` runs): the per-unit adaptive models, the rule and the alpha(epsilon) formula.

Not an experiment (no TOML). Journal bar: ``research/JOURNAL_DECISION_CONTROLLER.md`` v4.

Method. Per unit i an adaptive model of the centred peer residual r gives the one-step-ahead innovation e_t,i (state
before day t's update); the p-value is p = Phi(z), z = e (``xs`` False) or z = the day's cross-sectional robust z of e
(``xs`` True), lower tail only (a deficit). FIXED rule: an alarm opens after ``n`` consecutive valid days with p <
alpha and closes after ``m`` consecutive valid days with p >= alpha (NaN days hold every state). alpha comes from the
operator's epsilon by ``alpha_of`` (renewal formula below), never from realised rates.

alpha(epsilon, n, m). Under i.i.d. uniform p each valid day exceeds with probability alpha. The state machine
alternates idle and alarmed phases. Idle: the opening day is the first day completing a run of n exceedances; with
q = 1 - alpha the expected number of trials is T_n = (1 - alpha^n) / ((1 - alpha) alpha^n). Alarmed: it closes on the
first run of m non-exceedances (exceedances reset the counter); W_m = (1 - q^m) / ((1 - q) q^m) trials. Both counters
restart from zero at the closing day, so a cycle lasts T_n + W_m valid days and the opening rate per valid day is
lambda(alpha; n, m) = 1 / (T_n + W_m). ``alpha_of`` inverts lambda(alpha) = epsilon / 365.25 on the increasing branch
(brentq). n = 1: lambda = alpha (1 - alpha)^m.

Models.
- ``sb``: the author's safeband (``safeband.anomaly.GaussianScorer`` over ``river`` Rolling(Gaussian, t_e), q = 0.99735,
  grace 20, protection gate and change-point re-basing with t_a = round(t_e / 4)), vectorised over units. Verified
  against the package itself (``tests/test_jam_core.py``; ``d5sb_core.innovations`` is the reference). e =
  (x - mu) / max(sd, floor), floor = 0.1 x the fleet median history robust sigma.
- ``fast``: ``fleetmon._innovations``: rolling median over the last ``t_e`` learned samples + clipped AR(1)
  (half-life 30 d), innovation scaled by the unit's rolling MAD (floored), verified against ``fleetmon._innovations``.
- ``freeze``: the unit's model update is skipped on every day on which its alarm is open after the day's rule update
  (its sample is not learned, and neither is any state of the model).
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from anomalydetection.core.model import MAD_TO_SIGMA
from anomalydetection.fleetmon import AR_CLIP, AR_HALF_LIFE, FAST_WARMUP
from anomalydetection.peer import SCALE_FLOOR

DAYS_PER_YEAR = 365.25
SB_Q = 0.99735
SB_GRACE = 20
MIN_XS_UNITS = 5


# ─── alpha(epsilon) ───────────────────────────────────────────────────────────


def opening_rate(alpha: float, n: int, m: int) -> float:
    """lambda(alpha; n, m): openings per valid day of the n-run / m-clear rule under i.i.d. uniform p."""
    q = 1.0 - alpha
    t_n = (1.0 - alpha**n) / (q * alpha**n)
    w_m = (1.0 - q**m) / (alpha * q**m)
    return 1.0 / (t_n + w_m)


def alpha_of(eps: float, n: int, m: int) -> tuple[float, bool]:
    """alpha with opening_rate(alpha, n, m) = eps / 365.25 on the increasing branch; (alpha, resolvable)."""
    target = eps / DAYS_PER_YEAR
    grid = np.geomspace(1e-14, 0.999, 4000)
    lam = np.array([opening_rate(a, n, m) for a in grid])
    peak = int(np.argmax(lam))
    if target >= lam[peak]:
        return float(grid[peak]), False
    return float(brentq(lambda a: opening_rate(a, n, m) - target, grid[0], grid[peak], xtol=1e-15, rtol=1e-12)), True


# ─── Engines ──────────────────────────────────────────────────────────────────


class SbEngine:
    """safeband GaussianScorer per unit, vectorised (see module docstring)."""

    def __init__(self, n_units: int, window: int, floor: float, grace: int = SB_GRACE, q: float = SB_Q) -> None:
        self.W, self.floor, self.grace, self.q = window, floor, grace, q
        self.thr = float(ndtri(q))
        self.t_a = max(1, round(window / 4))
        self.buf = np.full((window, n_units), np.nan)
        self.pos = np.zeros(n_units, dtype=int)
        self.cnt = np.zeros(n_units, dtype=int)
        self.run = np.zeros(n_units, dtype=int)
        self.len = np.zeros(n_units, dtype=int)
        self.n_rebased = 0
        self.flag = np.zeros(n_units, dtype=bool)
        self.cols = np.arange(n_units)

    def predict(self, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
        e = np.full(len(x), np.nan)
        self.flag = np.zeros(len(x), dtype=bool)
        scored = valid & (self.cnt >= self.grace)
        if not scored.any():
            return e
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(self.buf, axis=0)
            sd = np.nanstd(self.buf, axis=0, ddof=1)
        ok = scored & np.isfinite(mu)
        sd_ok = np.where(np.isfinite(sd), sd, 0.0)
        e[ok] = (x[ok] - mu[ok]) / np.maximum(sd_ok[ok], self.floor)
        degenerate = ok & ~(sd_ok > 0)
        normal = ok & ~degenerate
        self.flag[normal] = np.abs(x[normal] - mu[normal]) > self.thr * sd_ok[normal]
        self.flag[degenerate] = (self.cnt[degenerate] > self.grace) & (x[degenerate] != mu[degenerate])
        return e

    def learn(self, x: np.ndarray, valid: np.ndarray, allow: np.ndarray) -> None:
        act = valid & allow
        if not act.any():
            return
        f = self.flag & act
        self.run = np.where(act, np.where(f, self.run + 1, 0), self.run)
        self.len = np.where(act, np.minimum(self.len + 1, self.t_a), self.len)
        drift = act & (self.len > 0) & (self.run >= self.len)
        go = act & (~f | drift)
        self.n_rebased += int((f & drift).sum())
        idx = self.cols[go]
        self.buf[self.pos[idx], idx] = x[idx]
        self.pos[idx] = (self.pos[idx] + 1) % self.W
        self.cnt[idx] = np.minimum(self.cnt[idx] + 1, self.W)


class FastEngine:
    """``fleetmon._innovations`` with a per-day predict / learn split (freeze hook)."""

    def __init__(self, n_units: int, window: int) -> None:
        self.N, self.W = n_units, window
        self.a = 1.0 - 2.0 ** (-1.0 / AR_HALF_LIFE)
        self.vals = [deque(maxlen=window) for _ in range(n_units)]
        self.absd = [deque(maxlen=window) for _ in range(n_units)]
        self.seen = np.zeros(n_units, dtype=int)
        self.dprev = np.full(n_units, np.nan)
        self.sxy = np.zeros(n_units)
        self.sxx = np.zeros(n_units)
        self._pending: dict[int, tuple[float, float, float]] = {}
        self._day_scale = np.full(n_units, np.nan)
        self._floor = 0.0

    def predict(self, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
        N = self.N
        scale = np.array([MAD_TO_SIGMA * np.median(self.absd[i]) if self.seen[i] >= FAST_WARMUP else np.nan
                          for i in range(N)])  # fmt: skip
        pos = scale[np.isfinite(scale) & (scale > 0)]
        self._floor = SCALE_FLOOR * float(np.median(pos)) if pos.size else 0.0
        self._scale = scale
        e = np.full(N, np.nan)
        self._pending = {}
        for i in map(int, np.flatnonzero(valid)):
            if self.seen[i] + 1 <= FAST_WARMUP:
                continue
            xi = float(x[i])
            base = float(np.median(self.vals[i]))
            pred = (
                base + float(np.clip(self.sxy[i] / self.sxx[i], 0.0, 0.95)) * self.dprev[i] if self.sxx[i] > 0 else base
            )
            s = max(float(self._scale[i]), self._floor, 1e-12)
            e[i] = (xi - pred) / s
            self._pending[i] = (base, pred, s)
        return e

    def learn(self, x: np.ndarray, valid: np.ndarray, allow: np.ndarray) -> None:
        for i in map(int, np.flatnonzero(valid & allow)):
            xi = float(x[i])
            self.seen[i] += 1
            if self.seen[i] <= FAST_WARMUP:
                self.vals[i].append(xi)
                if self.seen[i] == FAST_WARMUP:
                    level = float(np.median(self.vals[i]))
                    self.absd[i].extend(abs(v - level) for v in self.vals[i])
                continue
            base, pred, s = self._pending[i]
            dv = float(np.clip(xi - base, -AR_CLIP * s, AR_CLIP * s))
            if np.isfinite(self.dprev[i]):
                self.sxy[i] = (1 - self.a) * self.sxy[i] + self.a * dv * self.dprev[i]
                self.sxx[i] = (1 - self.a) * self.sxx[i] + self.a * self.dprev[i] ** 2
            self.dprev[i] = dv
            self.absd[i].append(abs(xi - pred))
            self.vals[i].append(xi)


# ─── Spec and driver ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Amr:
    family: Literal["sb", "fast"] = "sb"
    horizon: int = 30
    freeze: bool = False
    xs: bool = False
    n: int = 3
    m: int = 3

    @property
    def key(self) -> str:
        return f"{self.family}|W{self.horizon}|fz{int(self.freeze)}|xs{int(self.xs)}|n{self.n}|m{self.m}"

    @property
    def model_key(self) -> tuple[str, int]:
        return self.family, self.horizon

    @property
    def complexity(self) -> int:
        """Simplicity for ties: no freeze, no cross-section, safeband (the published model), short rule."""
        return int(self.freeze) + int(self.xs) + int(self.family != "sb") + (self.n - 1) // 2 + (self.m > 3)

    def as_dict(self) -> dict[str, Any]:
        return {"family": self.family, "horizon": self.horizon, "freeze": self.freeze, "xs": self.xs, "n": self.n,
                "m": self.m}  # fmt: skip


def amr_from_key(key: str) -> Amr:
    fam, w, fz, xs, n, m = key.split("|")
    return Amr(fam, int(w[1:]), bool(int(fz[2:])), bool(int(xs[2:])), int(n[1:]), int(m[1:]))  # type: ignore


def make_engine(spec: Amr, n_units: int, floor: float):
    return SbEngine(n_units, spec.horizon, floor) if spec.family == "sb" else FastEngine(n_units, spec.horizon)


def xs_z(e: np.ndarray) -> np.ndarray:
    """One day's cross-sectional robust z of e (NaN on days with < MIN_XS_UNITS values or zero MAD)."""
    ok = np.isfinite(e)
    if ok.sum() < MIN_XS_UNITS:
        return np.full(len(e), np.nan)
    med = np.median(e[ok])
    mad = MAD_TO_SIGMA * np.median(np.abs(e[ok] - med))
    if not mad > 0:
        return np.full(len(e), np.nan)
    return np.where(ok, (e - med) / mad, np.nan)


def innovations(r: np.ndarray, spec: Amr, floor: float) -> np.ndarray:
    """Innovations e (T x N) of the model with no freeze (it does not depend on the rule)."""
    T, N = r.shape
    eng = make_engine(spec, N, floor)
    e = np.empty((T, N))
    allow = np.ones(N, dtype=bool)
    for t in range(T):
        valid = ~np.isnan(r[t])
        e[t] = eng.predict(r[t], valid)
        eng.learn(r[t], valid, allow)
    return e


def apply_xs(e: np.ndarray) -> np.ndarray:
    return np.vstack([xs_z(row) for row in e])


def run_rule(z: np.ndarray, k: float, n: int, m: int) -> np.ndarray:
    """The fixed rule on a z matrix: open after n valid days with z < -k, close after m valid days with z >= -k."""
    T, N = z.shape
    cnt = np.zeros(N, dtype=int)
    clear = np.zeros(N, dtype=int)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    for t in range(T):
        row = z[t]
        valid = ~np.isnan(row)
        cond = valid & (row < -k)
        cnt = np.where(valid, np.where(cond, cnt + 1, 0), cnt)
        clear = np.where(alarm & valid, np.where(cond, 0, clear + 1), clear)
        opened = ~alarm & (cnt >= n)
        alarm = (alarm & (clear < m)) | opened
        clear = np.where(alarm, clear, 0)
        out[t] = alarm
    return out


def run_amr_freeze(r: np.ndarray, spec: Amr, floor: float, k: float) -> np.ndarray:
    """Model and rule day by day, the unit's update skipped while its alarm is open (``Amr.freeze``)."""
    T, N = r.shape
    eng = make_engine(spec, N, floor)
    cnt = np.zeros(N, dtype=int)
    clear = np.zeros(N, dtype=int)
    alarm = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    for t in range(T):
        x = r[t]
        valid = ~np.isnan(x)
        e = eng.predict(x, valid)
        row = xs_z(e) if spec.xs else e
        ok = ~np.isnan(row)
        cond = ok & (row < -k)
        cnt = np.where(ok, np.where(cond, cnt + 1, 0), cnt)
        clear = np.where(alarm & ok, np.where(cond, 0, clear + 1), clear)
        opened = ~alarm & (cnt >= spec.n)
        alarm = (alarm & (clear < spec.m)) | opened
        clear = np.where(alarm, clear, 0)
        out[t] = alarm
        eng.learn(x, valid, ~alarm)
    return out


def k_of_alpha(alpha: float) -> float:
    return float(-ndtri(alpha))


_ = ndtr
