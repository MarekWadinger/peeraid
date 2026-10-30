# type: ignore
# ruff: noqa: E501
"""Tables of ``review6_prestatement.md`` (C1, C2, C3) into ``results/review6/*.csv`` from the latest clean runs of ``review6_c1``,
``review6_c2``, ``review6_c3``. Run: ``uv run python experiments/review6_summarise.py``."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from anomalydetection.blockboot import percentile_interval, stratified_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review6"
N_BOOT = 2000
BUDGETS = (0.056, 0.005)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
latest = rs.latest


def c1() -> None:
    res = latest("review6_c1")
    fl = {f["fleet"]: f for f in res["fleets"]}
    rows = rs.compare(
        fl,
        ("decoupled", "published"),
        ("combined", "matched:decoupled"),
        {"pair": "separate (k=1) minus combined matched to the separate monitor's total"},
        bins=("all",),
    )
    pd.DataFrame(rows).to_csv(OUT / "C1_recall.csv", index=False)
    rows = rs.compare(
        fl,
        ("decoupled", "published"),
        ("combined", "published"),
        {"pair": "context: separate minus combined at k = 1 (unmatched)"},
        bins=("all",),
    )
    pd.DataFrame(rows).to_csv(OUT / "C1_context_published.csv", index=False)
    pts = []
    for f, v in fl.items():
        for m, mode in (("decoupled", "published"), ("combined", "published"), ("combined", "matched:decoupled")):
            r = rs.row_of(v, m, mode)
            pts.append({"fleet": f, "method": m, "mode": mode, "k": r["params"]["k"], "ok": r["ok"], "n_false_exempt": r["metrics"]["n_false_exempt"],
                        "target": r["params"].get("target_false_exempt"), "recall": r["metrics"]["recall"], "n_faults": v["n_episodes"],
                        "n_start_open": r["params"]["n_start_open"], "n_detected": r["metrics"]["n_detected"]})  # fmt: skip
    p = pd.DataFrame(pts)
    p.to_csv(OUT / "C1_points.csv", index=False)
    tot = p.groupby(["method", "mode"])[["n_false_exempt", "n_start_open", "n_faults", "n_detected"]].sum()
    tot["share_start_open"] = tot["n_start_open"] / tot["n_faults"]
    tot.to_csv(OUT / "C1_pooled_start_open.csv")
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "C1_provenance.csv", index=False)


def tint(d):
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    h = (
        float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        if len(d) > 1 and d.std(ddof=1) > 0
        else 0.0
    )
    return m, m - h, m + h


def read_at(rate: np.ndarray, rec: np.ndarray, budget: float) -> float:
    """Recall at a false-opening rate: curve collapsed to distinct rates (mean recall at equal rate), linear interpolation;
    NaN if the budget lies outside the swept range of rates."""
    u = np.unique(rate)
    r = np.array([rec[rate == x].mean() for x in u])
    if budget < u.min() - 1e-12 or budget > u.max() + 1e-12:
        return float("nan")
    return float(np.interp(budget, u, r))


def read_below(rate: np.ndarray, rec: np.ndarray, budget: float) -> float:
    """Supplementary (not the pre-stated reading): recall at the largest swept rate not above the budget (no interpolation)."""
    ok = rate <= budget + 1e-12
    if not ok.any():
        return float("nan")
    return float(rec[rate == rate[ok].max()].mean())


def c2() -> None:
    res = latest("review6_c2")
    cl = pd.DataFrame(res["clean"])
    cl["rate"] = cl["n_open"] / cl["string_years"]
    cl.to_csv(OUT / "C2_false_curve.csv", index=False)
    rc_ = pd.DataFrame(res["recall"])
    rc_["recall"] = rc_["n_new"] / rc_["n"]
    rows, curves = [], []
    for kind in ("outage", "step"):
        d = rc_[rc_["kind"] == kind]
        for k in (1, 3):
            g = d[d["on_delay"] == k].groupby("d_big")["recall"].mean().reset_index()
            g["rate"] = g["d_big"].map(cl[cl["on_delay"] == k].set_index("d_big")["rate"])
            g["kind"], g["on_delay"] = kind, k
            curves.append(g)
        for b in BUDGETS:
            per, below = {}, {}
            for k in (1, 3):
                rate = cl[cl["on_delay"] == k].sort_values("d_big")["rate"].to_numpy()
                dg = cl[cl["on_delay"] == k].sort_values("d_big")["d_big"].to_numpy()
                per[k], below[k] = [], []
                for _s, ds in d[d["on_delay"] == k].groupby("seed"):
                    rec = ds.set_index("d_big").loc[dg, "recall"].to_numpy()
                    per[k].append(read_at(rate, rec, b))
                    below[k].append(read_below(rate, rec, b))
            a1, a3 = np.array(per[1]), np.array(per[3])
            row = {"kind": kind, "budget_per_string_year": b, "n_seeds": len(a1)}
            for k, a in ((1, a1), (3, a3)):
                row[f"recall_{k}d"] = float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
                row[f"min_rate_{k}d"] = float(cl[cl["on_delay"] == k]["rate"].min())
                row[f"max_rate_{k}d"] = float(cl[cl["on_delay"] == k]["rate"].max())
            if np.isfinite(a1).all() and np.isfinite(a3).all():
                m, lo, hi = tint(a1 - a3)
                row |= {"diff_1d_minus_3d": m, "lo": lo, "hi": hi, "status": "reachable"}
            else:
                row |= {"diff_1d_minus_3d": np.nan, "lo": np.nan, "hi": np.nan, "status": "not reachable"}
            row |= {"supp_no_interp_1d": float(np.mean(below[1])), "supp_no_interp_3d": float(np.mean(below[3])),
                    "supp_diff": float(np.mean(np.array(below[1]) - np.array(below[3])))}  # fmt: skip
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "C2_budget_reading.csv", index=False)
    pd.concat(curves).to_csv(OUT / "C2_curves.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "C2_provenance.csv", index=False)


def c3() -> None:
    res = latest("review6_c3")
    nu, nm = res["n_units"], len(res["months"])
    ue, me = np.asarray(res["unit_of_episode"]), np.asarray(res["month_of_episode"])
    onset = np.asarray(res["onset"])
    n_ep = len(ue)
    grid = np.asarray(res["grid"])
    D = np.array(res["ours_det"], dtype=float)  # G x n_ep
    rule = np.asarray(res["rule_det"], dtype=float)
    uc = stratified_counts(np.zeros(nu, dtype=int), N_BOOT, seed=0)
    mc = stratified_counts(np.zeros(nm, dtype=int), N_BOOT, seed=1)

    def wcount(u, m):
        u, m = np.asarray(u, dtype=int), np.asarray(m, dtype=int)
        return (uc[:, u] * mc[:, m]).sum(axis=1) if len(u) else np.zeros(N_BOOT)

    target = wcount(res["rule_false_u"], res["rule_false_m"])
    cnt = np.column_stack(
        [wcount(u, m) for u, m in zip(res["ours_false_u"], res["ours_false_m"], strict=True)]
    )  # draws x G
    # closest realised count; ties -> the LARGEST cut (fewest alarms, conservative for ours)
    dist = np.abs(cnt - target[:, None])
    pick = (len(grid) - 1) - np.argmin(dist[:, ::-1], axis=1)
    realised = cnt[np.arange(N_BOOT), pick]
    in_band = (realised >= 0.8 * target) & (realised <= 1.25 * target) & (target > 0)
    nunits = pd.DataFrame({"onset": onset, "u": ue}).groupby("onset")["u"].transform("nunique").to_numpy()
    cluster = nunits >= 5  # post-hoc posthoc definition: onset day shared by >= 5 turbines
    rows = []
    for scope, keep in (("all", np.ones(n_ep, bool)), ("without_cluster", ~cluster)):
        W = (uc[:, ue] * mc[:, me]) * keep[None, :]
        den = W.sum(axis=1)
        ok = den > 0
        r_rule = (W * rule[None, :]).sum(axis=1)[ok] / den[ok]
        sel = D[pick].astype(float)  # draws x n_ep (ours at the re-matched cut of each draw)
        r_re = (W * sel).sum(axis=1)[ok] / den[ok]
        j0 = int(np.argmin(np.abs(grid - res["point_cut"])))
        r_fix = (W * D[j0][None, :]).sum(axis=1)[ok] / den[ok]
        for label, a, mask in (("re-matched in every draw", r_re, np.ones(ok.sum(), bool)),
                               ("re-matched, draws with a match in 0.8-1.25 only", r_re, in_band[ok]),
                               ("fixed point-estimate cut (replication of the stored interval)", r_fix, np.ones(ok.sum(), bool))):  # fmt: skip
            d = (a - r_rule)[mask]
            lo, hi = percentile_interval(d)
            rows.append({"scope": scope, "variant": label, "n_faults": int(keep.sum()), "draws": int(mask.sum()),
                         "point_ours": float(D[j0][keep].mean()) if "fixed" in label else float("nan"),
                         "point_rule": float(rule[keep].mean()), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                         "lo": float(lo), "hi": float(hi)})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "C3_intervals.csv", index=False)
    pd.DataFrame([{"draws": N_BOOT, "share_draws_in_band": float(in_band.mean()), "target_false_median": float(np.median(target)),
                   "realised_median": float(np.median(realised)), "cut_median": float(np.median(grid[pick])),
                   "cut_p2.5": float(np.percentile(grid[pick], 2.5)), "cut_p97.5": float(np.percentile(grid[pick], 97.5)),
                   "point_cut": res["point_cut"], "point_target": res["point_target"], "point_realised": res["point_realised"],
                   "n_cluster_faults": int(cluster.sum()), "n_faults": n_ep, "run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "C3_draws.csv", index=False)  # fmt: skip


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c1()
    c2()
    c3()
    print(json.dumps({"ok": True}))
