# type: ignore
# ruff: noqa: E501, B023, E731
"""H1, H2, H3 of ``review11_prestatement.md`` (Hill of Towie, Penmanshiel, Kelmarsh; development years, published labels, 293 stops).

Harness, strict credit, exempt convention, log-bisection matching and per-stop table as ``review3_wind`` (A1, floor 24 h): ours 1 d and ours 3 d
(outage alarm, rolling baseline) matched to the duration rule's (``rule_xy``) exempt false count (``matched:rule_xy``), n_def with the matched
three-day cut. On top:

- H1: per labelled stop, how it ended. Penmanshiel / Kelmarsh: status rows of the turbine starting between the stop's first second and 1 h after
  its last second (site action: Message "on site" / "without login" or service category "Manual stop (service)"; else remote action: Message
  "Manual stop - remote" or category "Remote stop"; else none). Hill of Towie: commanded-stop timer ``wtc_ScComSto_timeon`` non-zero in any 10-min
  period from the run's first to 1 h after its last period (proxy), else none. Exact start / end seconds are rebuilt here from the library's
  private run builders (``_cubico_stops`` and the merge rule of ``cubico_fault_labels``; the ``_hot_downtime`` run rule), checked against the
  library's episodes.
- H2: label-free match. Primary (the pre-statement's wording): the three-day alarm at its ``matched:rule_xy`` cut; our one-day cut bisected so its
  total openings (all openings, ``n_open``) match the three-day alarm's. Secondary (labelled as such): both alarms bisected to the duration rule's
  total openings at its published setting.
- H3: per farm, each alarm's cut bisected to its exempt false count = round(eps x turbine-years) for eps in {0.5, 1.0}; bracket (0.06, 1.5), widened
  to (0.06, 3.0) only when that match fails (as F3 / ``review_wind`` ``matched_ext``); the bracket used is stored.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection import datasets as ds
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _sib(name):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _sib("review_core")
w3 = _sib("review3_wind")
tc, _sb, Row = rc.tc, rc._sb, rc.Row
HOUR = 3600e9


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]
    budgets: list[float] = [0.5, 1.0]
    # None: the duration rule at its published setting (the plan). A number: the duration rule tuned to that many exempt
    # false alarms per turbine-year (``review_core.rule_xy_out``), so every count matched to it sits at that budget.
    budget_false: float | None = None


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_episodes: int
    months: list[str]
    units: list[str]
    cell_years: list[list[float]]
    dur_days: list[int]
    n_def: list[int]
    c3: float | None
    stops: list[dict]
    rows: list[Row]


class Result(ExperimentResult):
    fleets: list[Fleet]
    seconds: float


# --- H1: exact stop windows and logged actions -------------------------------------------------------------------------


def cubico_runs(farm: str, root) -> pd.DataFrame:
    """Runs of ``cubico_fault_labels`` (24 h, merge 1 h, default exclusion) with exact first / last second (ns)."""
    prefix = ds.CUBICO_FARMS[farm]
    stops = ds._cubico_stops(
        ds._cubico_parts(Path(root), farm, "status", None), prefix, "Forced outage", ds.CUBICO_COMMANDED
    )
    merge_ns, need_ns = int(1.0 * HOUR), int(24.0 * HOUR)
    out = []
    for unit, g in stops.sort_values(["unit", "start"]).groupby("unit"):
        runs: list[list[int]] = []
        st = g["start"].to_numpy(dtype="datetime64[ns]").astype(np.int64).tolist()
        for s, e in zip(st, g["end"].to_numpy(dtype="datetime64[ns]").astype(np.int64).tolist(), strict=True):
            if runs and s - runs[-1][1] <= merge_ns:
                runs[-1][1] = max(runs[-1][1], e)
            else:
                runs.append([s, e])
        out += [{"unit": unit, "s": s, "e": e} for s, e in runs if e - s >= need_ns]
    r = pd.DataFrame(out)
    r["d0"] = pd.to_datetime(r["s"]).dt.normalize()
    r["d1"] = pd.to_datetime(r["e"] - 1).dt.normalize()
    return r


def cubico_actions(farm: str, root, scored: pd.DataFrame) -> list[dict]:
    runs = cubico_runs(farm, root)
    status = ds._cubico_parts(Path(root), farm, "status", None)
    prefix = ds.CUBICO_FARMS[farm]
    status = status.assign(
        unit=prefix + "." + status["turbine"], t=pd.to_datetime(status["Timestamp start"], errors="coerce")
    )
    status = status.dropna(subset=["t"])
    msg, cat = status["Message"].fillna("").str.lower(), status["Service contract category"].fillna("")
    status = status.assign(
        site=msg.str.contains("on site")
        | msg.str.contains("without login")
        | cat.str.contains("Manual stop (service)", regex=False),
        remote=msg.str.contains("manual stop - remote") | cat.str.contains("Remote stop", regex=False),
    )
    out = []
    for u, o, e in scored[["unit", "onset", "end"]].itertuples(index=False):
        m = runs[(runs["unit"] == u) & (runs["d0"] <= e) & (runs["d1"] >= o)]
        if m.empty:
            out.append({"unit": u, "onset": str(o.date()), "end": str(e.date()), "cls": "unmatched", "n_runs": 0})
            continue
        t0, t1 = pd.Timestamp(int(m["s"].min())), pd.Timestamp(int(m["e"].max())) + pd.Timedelta(hours=1)
        w = status[(status["unit"] == u) & (status["t"] >= t0) & (status["t"] <= t1)]
        cls = "site" if w["site"].any() else ("remote" if w["remote"].any() else "none")
        out.append({"unit": u, "onset": str(o.date()), "end": str(e.date()), "cls": cls, "n_runs": int(len(m)),
                    "n_site_rows": int(w["site"].sum()), "n_remote_rows": int(w["remote"].sum()), "first": str(t0), "last": str(t1)})  # fmt: skip
    return out


def hot_actions(scored: pd.DataFrame) -> list[dict]:
    roots = [ds.EXTERNAL_DIR] + (
        [ds.EXTERNAL_DIR / ds.HOT_HELDOUT] if (ds.EXTERNAL_DIR / ds.HOT_HELDOUT).is_dir() else []
    )
    scada = ds._hot_scada_roots(roots, None)
    ready, com = scada["wtc_ScReToOp_timeon"], scada["wtc_ScComSto_timeon"]
    merge = round(1.0 * ds._HOT_DOWN_MERGE)
    runs = []
    for unit in ready.columns:
        idx = np.flatnonzero((ready[unit] < ds._HOT_DOWN_READY_S).to_numpy())
        if not len(idx):
            continue
        gaps = np.flatnonzero(np.diff(idx) > merge + 1)
        for a, b in zip(idx[np.r_[0, gaps + 1]], idx[np.r_[gaps, len(idx) - 1]], strict=True):
            if (b - a + 1) * ds._HOT_PERIOD <= pd.Timedelta(hours=24.0):
                continue
            span = slice(a, b + 1)
            cause = {c: np.nansum(scada[f][unit].to_numpy()[span]) for f, c in ds._HOT_STOP_CAUSE.items()}
            mx = max(cause.values())
            cls = max(cause, key=lambda k: (cause[k], -list(cause).index(k))) if mx > 0 else "unavailable"
            if cls != "fault":
                continue
            c_on = float(np.nansum(com[unit].to_numpy()[a : b + 1 + ds._HOT_DOWN_MERGE])) > 0
            runs.append(
                {
                    "unit": unit,
                    "d0": ready.index[a].normalize(),
                    "d1": ready.index[b].normalize(),
                    "commanded": bool(c_on),
                }
            )
    runs = pd.DataFrame(runs)
    out = []
    for u, o, e in scored[["unit", "onset", "end"]].itertuples(index=False):
        m = runs[(runs["unit"] == u) & (runs["d0"] <= e) & (runs["d1"] >= o)]
        if m.empty:
            out.append({"unit": u, "onset": str(o.date()), "end": str(e.date()), "cls": "unmatched", "n_runs": 0})
            continue
        out.append(
            {
                "unit": u,
                "onset": str(o.date()),
                "end": str(e.date()),
                "cls": "commanded" if m["commanded"].any() else "none",
                "n_runs": int(len(m)),
            }
        )
    return out


# --- matching helpers ----------------------------------------------------------------------------------------------------


def n_open(c, b, out) -> int:
    return int(c.score(b, out, c.PRIMARY_EPS, None)[0]["n_open"])


def match_open(c, b, make_out, target: int):
    outs, counts = {}, {}

    def count(x):
        if x not in outs:
            outs[x] = make_out(x)
            counts[x] = n_open(c, b, outs[x])
        return counts[x]

    x, n = tc.match_count(count, target, rc.BRACKET_EXT)
    ok = bool(c.MATCH_OK[0] * target <= n <= c.MATCH_OK[1] * target) if target > 0 else n == 0
    return x, n, ok, outs[x]


def one(c, sc, name: str, budgets: list[float], budget: float | None = None) -> Fleet:
    fold = w3.hot_fold(c, 24, {}) if name == "hot" else w3.cubico_fold(c, name, 24)
    b = c.Bench(name, fold=fold)
    units = b.ctx.units
    sim = rc.Sim(b)
    rows: list = []
    ours = lambda thr, k=1: rc.out_of(c, b, sim.episodes(thr, k))
    m_rxy = rc.add(rows, c, sc, b, "rule_xy", "published", rc.rule_xy_out(c, sc, b, budget), under=False)
    t_rxy = int(m_rxy["n_false_exempt"])
    knobs, outs = {}, {}
    for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
        x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), t_rxy, rc.BRACKET)
        knobs[nm], outs[nm] = float(x), out
        rc.add(rows, c, sc, b, nm, "matched:rule_xy", out, knob=float(x), ok=ok, under=False,
               params={"cut": float(x), "target_false_exempt": float(t_rxy), "realised_false_exempt": float(n)})  # fmt: skip
    sc_ep = b.ctx.scored
    dur = [int((e - o).days) + 1 for o, e in sc_ep[["onset", "end"]].itertuples(index=False)]
    c3 = knobs["ours_3d"]
    n_def = []
    for u, o, e in sc_ep[["unit", "onset", "end"]].itertuples(index=False):
        j = sim.cols.index(u)
        m = (sim.index >= o) & (sim.index <= e)
        xs = sim.x[m, j]
        n_def.append(int(((~np.isnan(xs)) & sim.en[m, j] & (xs < -c3)).sum()))
    # H2 primary: 1 d total openings = the 3 d alarm's total openings at its matched:rule_xy cut
    tgt3 = n_open(c, b, outs["ours_3d"])
    x, n, ok, out = match_open(c, b, lambda x: ours(x, 1), tgt3)
    rc.add(rows, c, sc, b, "ours_1d", "open:3d", out, knob=float(x), ok=ok, under=False,
           params={"cut": float(x), "target_open": float(tgt3), "realised_open": float(n)})  # fmt: skip
    # H2 secondary: both at the duration rule's total openings
    tgt_r = int(m_rxy["n_open"])
    for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
        x, n, ok, out = match_open(c, b, lambda x, k=k: ours(x, k), tgt_r)
        rc.add(rows, c, sc, b, nm, "open:rule_xy", out, knob=float(x), ok=ok, under=False,
               params={"cut": float(x), "target_open": float(tgt_r), "realised_open": float(n)})  # fmt: skip
    # H3
    uy = float(b.ctx.unit_years)
    for eps in budgets:
        tgt = int(round(eps * uy))
        for nm, k in (("ours_1d", 1), ("ours_3d", 3)):
            hi = rc.BRACKET[1]
            x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET)
            if not ok:
                hi = rc.BRACKET_EXT[1]
                x, n, ok, out = rc.match(c, sc, b, lambda x, k=k: ours(x, k), tgt, rc.BRACKET_EXT)
            rc.add(rows, c, sc, b, nm, f"budget:{eps}", out, knob=float(x), ok=ok, under=False,
                   params={"cut": float(x), "target_false_exempt": float(tgt), "realised_false_exempt": float(n), "bracket_hi": hi})  # fmt: skip
    # H1
    acts = hot_actions(sc_ep) if name == "hot" else cubico_actions(name, b_data(c), sc_ep)
    assert all(a["cls"] != "unmatched" for a in acts), [a for a in acts if a["cls"] == "unmatched"][:3]
    return Fleet(fleet=name, n_units=len(units), unit_years=uy, n_episodes=len(sc_ep), months=list(b.ctx.months), units=list(units),
                 cell_years=sc.cell_years(b), dur_days=dur, n_def=n_def, c3=c3, stops=acts, rows=rows)  # fmt: skip


def b_data(c):
    return c._jam.DATA


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    fleets = [one(c, sc, name, config.budgets, config.budget_false) for name in config.fleets]
    return Result(fleets=fleets, seconds=time.time() - t0)
