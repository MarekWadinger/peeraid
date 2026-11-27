# type: ignore
"""Shared code of the unified benchmark (``bench_*`` runs): every method on every labelled benchmark fleet.

Not an experiment (no TOML). Protocol and binding decisions: ``experiments/bench_protocol.md`` (committed before the
runs). One fleet per run (``bench_<fleet>.py`` + TOML wrappers around ``bench_eval.py``).

Frames unified here. The jam harness (``jam_core``: folds, ``score_full``, native baselines, online controllers,
adaptive model + fixed rule) and the jreal harness (``jreal_core``: fleet_monitor, peer baselines, loop baselines) are
run on ONE fold per fleet (history = the loaders' history cut, one causal forward pass) and scored by ONE function
(``jam_core.score_full``: event-level false rate raw / exempt, day-level FAR / MAR / AAD, recall, precision, F1, TTD
median / P90, plus recall by duration bin here). Budgets: every budget-type method gets B = ``budget_of(eps)`` tickets
per 100 unit-months, i.e. eps false-alarm-equivalent openings per unit-year (jam units; the jreal B in {2, 5, 10} are
not used).

Nothing is tuned: baselines run at their published / default calibration, our families at the configurations frozen in
the jam and jreal pre-registrations (``AMR_*``, ``CTL_KEY``, ``jreal_core.FM_FROZEN``).
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anomalydetection import competitors as _cp
from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.controller import ticket_controller  # noqa: F401  (documented dependency)
from anomalydetection.datasets import EXTERNAL_DIR
from anomalydetection.episodes import TICKET_COLUMNS
from anomalydetection.fleetmon import fleet_monitor


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from scipy.stats import norm as _norm  # noqa: E402

_norm_ppf = _norm.ppf
_jam = _sibling("jam_core")
_jreal = _sibling("jreal_core")
_types = _sibling("types_core")

# Frozen configurations (jam_preregistration.md, jreal_preregistration.md); never changed here.
AMR_SB = "sb|W60|fz1|xs1|n5|m7"
AMR_FAST = "fast|W30|fz1|xs1|n5|m7"
CTL_KEY = "block|g1|kmin1|kmax5|n2|od7"
CTL_STAT = "daily_z"
RQ_WINDOW = 90
"""Rolling-quantile window: 90, the pick of the pre-registered rule on the CORRECTED design run (jam.md erratum)."""
EPS_GRID = (0.1, 0.25, 0.5, 1.0)
PRIMARY_EPS = 0.5
RATE_BAND = (0.5, 1.2)
MATCH_OK = (0.8, 1.25)
"""A matched cell is ``ok`` when the realised openings are within [0.8, 1.25] x the target."""
REFERENCES = ("amr_fast", "ticket_controller", "fm_frozen")
NOT_APPLICABLE = {
    "farouq_pub": "published calibration eps = 0.01 per test with 3-week windows needs sub-daily data (a 21-day window "
    "has a smallest p of 1/22 > 0.01 and can never alarm); every benchmark fleet here is a daily frame, so only the "
    "approximate farouq_730 / farouq_exp rows exist",
    "trade_oracle": "Tier B, TrADe needs a labelled source entity and sets a per-sample cut: not run",
    "gamma_gmm": "Tier B, per-sample contamination estimator: not run",
    "pythresh": "Tier B, per-unit single-series thresholder (baselines.pythresh): not run in this benchmark",
}

FLEETS = {
    # name: (domain, label type, group in the cross-fleet ranking)
    "hot_ho": ("wind", "fault", "core"),
    "hot_design": ("wind", "fault", "core"),
    "penmanshiel": ("wind", "fault", "core"),
    "kelmarsh": ("wind", "fault", "core"),
    "2107": ("pv", "fault", "core"),
    "7333": ("pv", "fault", "core"),
    "9068": ("pv", "fault", "core"),
    "care_b2": ("wind", "status", "status"),
    "care_c2": ("wind", "status", "status"),
    "lead": ("buildings", "human", "breadth"),
}
JAM_FLEETS = ("7333", "9068", "penmanshiel", "kelmarsh")

DESIGN_FLEETS_JAM = ("2107", "hot_ho", "hot_design", "care_b2", "care_c2")
"""jam_design walk-forward fleets with real labels (the CARE >= 1 d variants of the same turbines for B / C)."""


def build_fold(name: str):
    """One fold per fleet, history as the loaders define it (jam ``heldout_fold`` or the jreal ``build_fleet`` cut)."""
    if name in JAM_FLEETS:
        return _jam.heldout_fold(name)
    f = _jreal.build_fleet(name)
    exempt = f.exempt
    if name == "hot_design":  # status-log exemption for 2020-24 (as jreal hot_ho does for 2016-19)
        exempt = _jreal.hot_exempt(list(range(2020, 2025)), EXTERNAL_DIR, f.X.index, f.X["Values"].columns)
    return _jam._slice(name, "bench", f.X, f.episodes, f.lost, f.history_end, f.X.index[-1], "string", exempt, "bench")


class Bench:
    """A fleet with every context the two harnesses need."""

    def __init__(self, name: str, fold: Any = None) -> None:
        self.name = name
        self.fold = build_fold(name) if fold is None else fold
        self.ctx = _jam.context(self.fold)
        f = self.fold
        self.fleet = _jreal.Fleet(name=name, X=f.X, episodes=f.episodes, lost=f.lost, history_end=f.hist_end,
                                  exempt=f.exempt)  # fmt: skip
        self.rctx = _jreal.make_context(self.fleet)
        assert self.rctx.monitored == self.ctx.units
        self.sk = _jam.Sk(f, f.groups)
        self.cfg = _jam.cfg_from_key(CTL_KEY)
        self.specs = {"sb": _jam.amr_from_key(AMR_SB), "fast": _jam.amr_from_key(AMR_FAST)}
        self.scored_units = self.ctx.scored["unit"].to_numpy()
        dur = (self.ctx.scored["end"] - self.ctx.scored["onset"]).dt.days.to_numpy() + 1
        self.dur_bin = np.where(dur <= 1, "1", np.where(dur <= 6, "2-6", "ge7"))
        self.target_openings = lambda eps: eps * self.ctx.unit_years
        self.cache: dict[Any, Any] = {}
        self.n_hist = int((f.X.index < f.hist_end).sum())


Out = tuple[pd.DataFrame, pd.DataFrame]
"""(alarms on the monitored days, tickets)."""


def _ctl(r: Any) -> Out:
    return r.alarms, r.tickets[TICKET_COLUMNS]


def _alarm_out(a: pd.DataFrame) -> Out:
    return a, _jam.as_tickets(a)


def _budget(eps: float) -> float:
    return _jam.budget_of(eps)


def _fm(b: Bench, B: float, cfg: dict[str, Any]) -> Out:
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()}
    res = fleet_monitor(b.fleet.X, b.fleet.history_end, B, groups=_jreal.GROUPS, **kw)
    alarms = reduce(lambda x, y: x | y, [a.astype(bool) for a in res.alarms.values()])
    return alarms, res.tickets[TICKET_COLUMNS]


def _peer(b: Bench, name: str, thr: float | None, B: float) -> Out:
    alarms = _jreal.peer_alarms(name, b.rctx, thr, B)
    if name == "rule_xy":  # alarm days = minor | major; tickets = runs of each rule apart
        return alarms, _jreal.peer_tickets(name, b.rctx, thr, B)
    return _alarm_out(alarms)


def _loop(b: Bench, name: str, B: float) -> Out:
    return _alarm_out(_jreal.loop_alarms(name, b.rctx, B))


@dataclass(frozen=True)
class Method:
    name: str
    role: str
    """"ours" (frozen config of our families), "extra" (stack_fast), "baseline"."""
    source: str
    """"jam" or "jreal": the harness the method came from."""
    nominal: Callable[[Bench, float], Out]
    """(bench, eps) -> output at the published / default calibration (budget methods: B = budget_of(eps))."""
    eps_mapped: bool
    """Does the nominal output depend on eps? False = one published operating point (computed once per fleet)."""
    group: str | None = None
    """Matched-row group (rows of one family share one knob): None = the method's own name."""
    knob: Callable[[Bench, float, float], Out] | None = None
    """(bench, eps, x) -> output at knob value x (bisected for matched rows)."""
    bracket: tuple[float, float, bool, bool] = (0.0, 1.0, True, False)
    """(lo, hi, openings increase with the knob, log scale)."""
    matched: bool = True
    score: Callable[[Bench], pd.DataFrame] | None = None
    """(bench) -> day x unit score on the monitored days (higher = more anomalous) for the top-k transferred metric."""
    tier: str = "C"
    """Tier of research/baselines.md section 3: "A" aligned competitor, "B" positioning, "C" ours / mechanism."""


def _cached(b: Bench, key: Any, fn: Callable[[], Any]) -> Any:
    if key not in b.cache:
        b.cache[key] = fn()
    return b.cache[key]


def _units(b: Bench, frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[u for u in b.ctx.units if u in frame.columns]]


def ali_E(b: Bench) -> pd.DataFrame:
    """Normalised daily energy of the fleet for the Ali peer index: Values / unit capacity (99.5 % quantile of the
    unit's history days; Ali uses the hourly kWh quantile)."""

    def make() -> pd.DataFrame:
        y = b.fold.X.xs("Values", level=0, axis=1).astype(float)
        cap = y.iloc[: b.n_hist].quantile(0.995).where(lambda c: c > 0)
        return y / cap

    return _cached(b, "ali_E", make)


def ali_frames(b: Bench) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _cached(b, "ali_scores", lambda: _cp.ali_peer_scores(ali_E(b), b.n_hist, None, True))


def zhao_frames(b: Bench) -> tuple[pd.DataFrame, pd.DataFrame]:
    def make() -> tuple[pd.DataFrame, pd.DataFrame]:
        out = _cp.zhao_outside(b.fold.X, groups="fleet")
        return _cp.zhao_daily_report(out, window=30)

    return _cached(b, "zhao", make)


def methods() -> list[Method]:
    J = _jam
    bud = (_jam.budget_of(1e-3), _jam.budget_of(100.0), True, True)
    wide_b = (0.05, 400.0, True, True)
    out: list[Method] = []

    def amr(fam: str) -> Method:
        key = AMR_SB if fam == "sb" else AMR_FAST
        spec = J.amr_from_key(key)

        def nom(b: Bench, eps: float, spec=spec) -> Out:
            a, t, _ = J.amr_run(b.fold, spec, eps)
            return a, t

        def knob(b: Bench, eps: float, x: float, spec=spec) -> Out:
            a, t, _ = J.amr_run(b.fold, spec, x)
            return a, t

        return Method(f"amr_{fam}", "ours", "jam", nom, True, None, knob, (0.005, 200.0, True, True))

    out += [amr("sb"), amr("fast")]

    # --- native static calibrations (jam) -------------------------------------------------------------------
    def nat(name: str, eps_mapped: bool, group: str | None, knob_name: str | None, br: tuple, matched: bool = True):
        def nom(b: Bench, eps: float) -> Out:
            return J.native(b.fold, name, eps, sk=b.sk)

        kn = None
        if knob_name is not None:

            def kn(b: Bench, eps: float, x: float) -> Out:
                return J.native(b.fold, knob_name, eps, knob=x, sk=b.sk)

        return Method(name, "baseline", "jam", nom, eps_mapped, group, kn, br, matched)

    out += [
        nat("leloux_pub", False, "leloux", "leloux_gauss", (0.3, 8.0, False, False)),
        nat("leloux_gauss", True, "leloux", None, (0.3, 8.0, False, False), matched=False),
        nat("skomedal_pub", False, "skomedal", "skomedal_eps", (0.02, 20.0, False, True)),
        nat("skomedal_eps", True, "skomedal", None, (0.02, 20.0, False, True), matched=False),
        nat("cosmo", True, None, "cosmo", (0.0, 4.0, False, False)),
        nat("cosmo_std", True, None, None, (0.0, 40.0, False, False), matched=False),
        nat("farouq_730", True, None, "farouq_730", (1e-7, 0.5, True, True)),
        nat("farouq_exp", True, None, "farouq_exp", (1e-7, 0.5, True, True)),
    ]

    def sbk(b: Bench, eps: float, x: float) -> Out:
        return J.native(b.fold, "safeband_pub", eps, knob=1.0 - x)

    out += [
        Method("safeband_pub", "baseline", "jam", lambda b, e: J.native(b.fold, "safeband_pub", e), False, "safeband",
               sbk, (1e-9, 0.5, True, True)),
        Method("safeband_eps", "baseline", "jam", lambda b, e: J.native(b.fold, "safeband_eps", e), True, "safeband",
               None, (1e-9, 0.5, True, True), False),
    ]  # fmt: skip

    # --- alarm-count controllers on daily_z (jam) ------------------------------------------------------------
    def ctlm(name: str, role: str) -> Method:
        if name == "ticket_controller":
            return Method(
                name, role, "jam",
                lambda b, e: _ctl(J.run_controller_budget(b.fold, CTL_STAT, e, b.cfg, _budget(e))),
                True, None,
                lambda b, e, x: _ctl(J.run_controller_budget(b.fold, CTL_STAT, e, b.cfg, x)), bud,
            )  # fmt: skip
        return Method(
            name, role, "jam", lambda b, e, n=name: _ctl(J.online(b.fold, n, e, CTL_STAT, b.cfg)), True, None,
            lambda b, e, x, n=name: _ctl(J.online(b.fold, n, e, CTL_STAT, b.cfg, target_budget=x)), bud,
        )  # fmt: skip

    out.append(ctlm("ticket_controller", "ours"))
    out += [ctlm(n, "baseline") for n in J.ONLINE]

    # --- rolling quantile, stack ----------------------------------------------------------------------------
    def rq(fam: str) -> Method:
        spec = J.amr_from_key(AMR_SB if fam == "sb" else AMR_FAST)

        def nom(b: Bench, e: float, spec=spec) -> Out:
            a, t, _ = J.rq_run(b.fold, RQ_WINDOW, e, spec.n, spec.m)
            return a, t

        def kn(b: Bench, e: float, x: float, spec=spec) -> Out:
            a, t, _ = J.rq_run(b.fold, RQ_WINDOW, e, spec.n, spec.m, alpha=x)
            return a, t

        return Method("rq_90", "baseline", "jam", nom, True, None, kn, (1e-7, 0.5, True, True))

    out += [rq("fast")]  # rq_sb is identical (same n, m, alpha, residuals): one rolling-quantile row, "rq_90"
    spec_f = J.amr_from_key(AMR_FAST)
    stat = f"amr_fast{spec_f.horizon}"
    out.append(Method(
        "stack_fast", "extra", "jam",
        lambda b, e: _ctl(J.run_controller_budget(b.fold, stat, e, b.cfg, _budget(e))), True, None,
        lambda b, e, x: _ctl(J.run_controller_budget(b.fold, stat, e, b.cfg, x)), bud,
    ))  # fmt: skip

    # --- fleet_monitor and the jreal baselines --------------------------------------------------------------
    fm_cfgs = {"fm_frozen": ("ours", _jreal.FM_FROZEN), "fm_library": ("baseline", _jreal.FM_LIBRARY),
               "fm_deep": ("baseline", _jreal.FM_DEEP), "fm_fast": ("baseline", {"channels": ("fast",)})}  # fmt: skip
    for nm, (role, cfg) in fm_cfgs.items():
        out.append(Method(
            nm, role, "jreal", lambda b, e, cfg=cfg: _fm(b, _budget(e), cfg), True, None,
            lambda b, e, x, cfg=cfg: _fm(b, x, cfg), wide_b,
        ))  # fmt: skip

    peer_br = {"rule_xy": (0.0, 0.2, False, False), "peers_leloux": (0.0, 3.0, False, False),
               "daily_z": (0.0, 3.5, False, False), "conformal_peer": (0.0, 3.0, False, False)}  # fmt: skip
    for nm, br in peer_br.items():
        mapped = nm in ("daily_z", "conformal_peer")
        out.append(Method(
            nm, "baseline", "jreal", lambda b, e, nm=nm: _peer(b, nm, None, _budget(e)), mapped, None,
            lambda b, e, x, nm=nm: _peer(b, nm, x, _budget(e)), br,
        ))  # fmt: skip
    for nm in ("raw_basic", "v1_od7w"):
        out.append(Method(
            nm, "baseline", "jreal", lambda b, e, nm=nm: _loop(b, nm, _budget(e)), True, None,
            lambda b, e, x, nm=nm: _loop(b, nm, x), wide_b,
        ))  # fmt: skip
    # --- Tier A competitors of research/baselines.md (aligned set) -----------------------------------------
    cos_k = float(-_norm_ppf(1e-5) / np.sqrt(30.0))
    out.append(Method(
        "cosmo_pub", "baseline", "jam",
        lambda b, e: _alarm_out(_units(b, _jam._b.cosmo_z(b.ctx.hist, b.ctx.mon, threshold=cos_k, standardise=True,
                                                          groups=b.fold.groups))),
        False, "cosmo", None, (0.0, 4.0, False, False), True, None, "A",
    ))  # fmt: skip
    out.append(Method(
        "sign_test", "baseline", "jreal",
        lambda b, e: _peer(b, "sign_test", None, _budget(e)), False, None,
        lambda b, e, x: _peer(b, "sign_test", x, _budget(e)), (-3.0, 8.0, False, False), True, None, "A",
    ))  # fmt: skip

    def cam(b: Bench, k: float) -> Out:
        return _alarm_out(_units(b, _cp.cambron_ewma(b.ctx.hist, b.ctx.mon, k=k, groups="fleet")))

    out.append(Method("cambron_ewma", "baseline", "jreal", lambda b, e: cam(b, 3.0), False, None,
                      lambda b, e, x: cam(b, x), (0.2, 12.0, False, False), True, None, "A"))  # fmt: skip

    def pap(b: Bench, alpha: float) -> Out:
        return _alarm_out(_units(b, _cp.papatheou_evs(b.ctx.hist, b.ctx.mon, alpha=alpha, groups="fleet")))

    out.append(Method("papatheou_evs", "baseline", "jreal", lambda b, e: pap(b, 0.01), False, None,
                      lambda b, e, x: pap(b, x), (1e-6, 0.5, True, True), True, None, "A"))  # fmt: skip

    def ali(b: Bench, alpha: float) -> Out:
        sc, ok = ali_frames(b)
        return _alarm_out(_units(b, _cp.ali_peer_alarms(sc, ok, b.n_hist, alpha=alpha)))

    def ali_score(b: Bench) -> pd.DataFrame:
        return _units(b, ali_frames(b)[0].iloc[b.n_hist :])

    out.append(Method("ali_peer_index", "baseline", "jreal", lambda b, e: ali(b, 0.01), False, None,
                      lambda b, e, x: ali(b, x), (1e-6, 0.5, True, True), True, ali_score, "A"))  # fmt: skip

    def zhao(b: Bench) -> Out:
        flagged, _ = zhao_frames(b)
        return _alarm_out(_units(b, flagged.iloc[b.n_hist :]))

    def zhao_score(b: Bench) -> pd.DataFrame:
        return _units(b, zhao_frames(b)[1].iloc[b.n_hist :])

    out.append(Method("zhao2019", "baseline", "jreal", lambda b, e: zhao(b), False, None, None, (0.0, 1.0, True, False),
                      False, zhao_score, "A"))  # fmt: skip

    def dz_score(b: Bench) -> pd.DataFrame:
        def make() -> pd.DataFrame:
            _, r_mon = _jreal._centred(b.rctx)
            return -_jreal._b._robust_daily_z(r_mon)

        return _units(b, _cached(b, "dz_score", make))

    def leloux_score(b: Bench) -> pd.DataFrame:
        return -_units(b, _jam.scores(b.fold, "leloux", PRIMARY_EPS).monitor)

    def amr_fast_score(b: Bench) -> pd.DataFrame:
        def make() -> pd.DataFrame:
            r, H, _ = _jam._residual_matrix(b.fold)
            e = _jam.amr_e(b.fold, b.specs["fast"])
            return -pd.DataFrame(e, index=r.index, columns=r.columns).iloc[H:]

        return _units(b, _cached(b, "amr_fast_score", make))

    def peeraid(b: Bench) -> Out:
        # The paper's outage alarm (option A, published setting), scored as in review_core.out_of.
        ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, groups=b.fold.groups, outage_baseline="rolling",
                                 persistent_baseline="frozen")  # fmt: skip
        ep = ep[(ep["type"] == "outage") & ep["unit"].isin(b.ctx.units)]
        return _alarm_out(_units(b, _types.alarm_frame(ep, b.ctx.mon.index, b.ctx.units)))

    out.append(Method("peeraid", "ours", "jreal", lambda b, e: peeraid(b), False, None, None, (0.0, 1.0, True, False),
                      False))  # fmt: skip

    tiers = {"skomedal_pub": "A", "skomedal_eps": "A", "leloux_pub": "A", "leloux_gauss": "A", "cosmo": "A",
             "cosmo_std": "A", "farouq_730": "A", "farouq_exp": "A", "rule_xy": "A", "safeband_pub": "B",
             "safeband_eps": "B"}  # fmt: skip
    scores = {"daily_z": dz_score, "leloux_pub": leloux_score, "amr_fast": amr_fast_score}
    return [replace(m, tier=tiers.get(m.name, m.tier), score=scores.get(m.name, m.score)) for m in out]


def match_rate(make: Callable[[float], Out], target: float, lo: float, hi: float, increasing: bool, log: bool,
               iters: int = 16) -> tuple[float, Out, int, bool]:  # fmt: skip
    """Knob whose opening count is closest to ``target`` (ties: fewer), label-free. Bisection on [lo, hi] (the bracket
    end that gives the fewest openings is widened up to 30 doublings if it still exceeds the target). Returns
    (knob, output, n_open, reached): ``reached`` is False if no knob in the bracket gets within MATCH_OK."""
    tr = np.log if log else (lambda v: v)
    inv = np.exp if log else (lambda v: v)
    cache: dict[float, tuple[Out, int]] = {}

    def f(y: float) -> int:
        x = float(inv(y))
        if x not in cache:
            r = make(x)
            cache[x] = (r, len(r[1]))
        return cache[x][1]

    a, b = float(tr(lo)), float(tr(hi))
    low_end = a if increasing else b  # the end with the fewest openings
    for _ in range(30):
        if f(low_end) <= target:
            break
        if increasing:
            a = low_end = (a - 1.0) if log else (a / 2.0 if a > 0 else -1.0)
        else:
            b = low_end = (b + 1.0) if log else (b * 2.0 if b > 0 else 1.0)
    f(a)
    f(b)
    ya, yb = f(a), f(b)
    if max(ya, yb) >= target and min(ya, yb) <= target:
        for _ in range(iters):
            m = 0.5 * (a + b)
            if (f(m) >= target) == increasing:
                b = m
            else:
                a = m
    best = min(cache.items(), key=lambda kv: (abs(kv[1][1] - target), kv[1][1]))
    x, (r, n) = best
    ok = target > 0 and MATCH_OK[0] * target <= n <= MATCH_OK[1] * target
    return x, r, n, bool(ok)


def recall_by_dur(b: Bench, ttd: np.ndarray) -> dict[str, float]:
    det = np.asarray(ttd) >= 0
    return {k: (float(det[b.dur_bin == k].mean()) if (b.dur_bin == k).any() else float("nan"))
            for k in ("1", "2-6", "ge7")}  # fmt: skip


DROP = ("open_by_month", "months")
TOPK = (1, 3, 5, 10, 20, 50, 100)
HORIZONS = (1, 7, 14)


def native_metrics(b: Bench, out: Out, m: dict[str, Any], eps: float | None, score: Any) -> dict[str, Any]:
    """The competitors' own metrics, transferred (research/baselines.md section 2): Gabel horizon P / R / FPR,
    Zhao top-k (methods with a score), Farouq NMDD and cumulative false alarms against eps x t, per-class recall."""
    alarms = _units(b, out[0]).astype(bool)
    obs = b.ctx.obs[alarms.columns].reindex(alarms.index).fillna(False)
    nat: dict[str, Any] = {"horizon": {}, "topk": {}}
    for h in HORIZONS:
        nat["horizon"][str(h)] = _cp.horizon_prf(alarms, b.ctx.ey, h, observed=obs)
    dur = ((b.ctx.scored["end"] - b.ctx.scored["onset"]).dt.days + 1).tolist()
    nat["nmdd"] = _cp.nmdd([int(d) for d in m["ttd"]], [int(d) for d in dur])
    if eps is not None:
        nat["cum_false"] = _cp.cumulative_false_curve(m["false_by_month"], m["unit_years_by_month"], eps)
    det = np.asarray(m["ttd"]) >= 0
    cls = b.ctx.scored["cls"].to_numpy()
    nat["recall_by_class"] = {str(c): float(det[cls == c].mean()) for c in np.unique(cls)}
    if score is not None:
        sc = score(b)
        pos = pd.DataFrame(False, index=sc.index, columns=sc.columns)
        for u, on, en in b.ctx.ey[["unit", "onset", "end"]].itertuples(index=False):
            if u in pos.columns:
                pos.loc[on:en, u] = True
        for k in TOPK:
            if k <= sc.shape[1] // 2:
                acc, nd = _cp.top_k_accuracy(sc, pos, k)
                nat["topk"][str(k)] = {"accuracy": acc, "days": nd}
    return nat


def score(
    b: Bench, out: Out, eps: float | None = None, score_fn: Any = None
) -> tuple[dict[str, Any], list[int], list[int]]:
    alarms, tickets = out
    m = _jam.score_full(alarms, tickets, b.fold, b.ctx)
    o, f, _ = _jam.per_unit_counts(tickets, b.fold, b.ctx)
    m = {k: v for k, v in m.items() if k not in DROP}
    m["recall_by_dur"] = recall_by_dur(b, np.asarray(m["ttd"]))
    m["n_by_dur"] = {k: int((b.dur_bin == k).sum()) for k in ("1", "2-6", "ge7")}
    m["false_rate_raw"] = m["n_false"] / m["unit_years"]
    m["false_rate_exempt"] = m["n_false_exempt"] / m["unit_years"]
    m["open_rate"] = m["n_open"] / m["unit_years"]
    m["native"] = native_metrics(b, out, m, eps, score_fn)
    return m, [int(v) for v in f.to_numpy()], [int(v) for v in o.to_numpy()]


paired_bootstrap = _jam.paired_bootstrap


# ─── In-sample flags ─────────────────────────────────────────────────────────────────────────────────────────

JAM_TUNED = ("amr_sb", "amr_fast", "rq_90", "ticket_controller", "stack_fast")
FM_ALL = ("fm_frozen", "fm_library", "fm_deep", "fm_fast")


def flag(method: str, fleet: str) -> str:
    """ "IS" = the method's config was selected on this fleet (in-sample); "DA" = design-adjacent: the method or its
    defaults were developed or evaluated earlier on this fleet's data (injected variant, other label variant, or an
    earlier pre-registered evaluation of the same controller) but its config was not selected on these labels;
    "" = no earlier use known. Baselines at published calibration are never flagged IS (nothing was tuned)."""
    if method in JAM_TUNED and fleet in DESIGN_FLEETS_JAM:
        return "IS"
    if method in FM_ALL and fleet == "hot_design":
        return "IS"
    if method in FM_ALL and fleet == "2107":
        return "DA"  # library defaults developed on the injected 2107 / 9069 series (jpv / d5 design runs)
    if method in ("raw_basic", "v1_od7w") and fleet in ("hot_design", "care_b2", "care_c2"):
        return "DA"  # e17 evaluated these loops on these fleets (pre-registered); configs from ratectl exploration
    if method in ("fm_frozen", "ticket_controller", "amr_fast", "amr_sb", "stack_fast") and fleet in JAM_FLEETS:
        return ""
    return ""
