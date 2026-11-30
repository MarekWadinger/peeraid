# type: ignore
# ruff: noqa: E501, B023
"""Tables of ``review3_prestatement.md`` into ``results/review3/*.csv`` from the latest clean runs of ``review3_wind``, ``review3_pv``, ``review3_a5``.
Wind / A5: unit x calendar-month paired bootstrap, 2000 draws (``review_summarise.compare``; energy-weighted as ``decoupling_summarise.e5``).
PV: t intervals over the fleet-seed runs. Run: ``uv run python experiments/review3_summarise.py``.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review3" + SUF)
N_BOOT = 2000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ds = _load("decoupling_summarise")
rs = ds.rs
tint = ds.tint


def ratio_pair(fl: dict, scopes: list[str], a: tuple, b: tuple, key: str):
    """Paired ratio of (sum over detected of ``key`` per fault) / (sum of whole-stop lost energy), a minus b, with the bootstrap interval."""
    num, den, unit, month, us, ms = [], [], [], [], [], []
    uo = mo = 0
    for i, f in enumerate(scopes):
        fl_ = fl[f]
        ea = rs.row_of(fl_, *a)["episodes"]
        w = np.asarray(fl_["lost_whole"], dtype=float)
        num.append(np.column_stack([fl_[key][a[0]], fl_[key][b[0]]]).astype(float))
        den.append(w)
        unit.append(np.asarray(ea["u"], dtype=int) + uo)
        month.append(np.asarray(ea["m"], dtype=int) + mo)
        us += [i] * len(fl_["units"])
        ms += [i] * len(fl_["months"])
        uo += len(fl_["units"])
        mo += len(fl_["months"])
    num, den, unit, month = np.vstack(num), np.concatenate(den), np.concatenate(unit), np.concatenate(month)
    d = two_way_ratio(
        num,
        den,
        unit,
        month,
        stratified_counts(np.array(us), N_BOOT, seed=0),
        stratified_counts(np.array(ms), N_BOOT, seed=1),
    )
    ra_, rb_ = num[:, 0].sum() / den.sum(), num[:, 1].sum() / den.sum()
    lo, hi = percentile_interval(d[:, 0] - d[:, 1])
    la, ha = percentile_interval(d[:, 0])
    lb, hb = percentile_interval(d[:, 1])
    return {
        "n_faults": len(den),
        "share_a": float(ra_),
        "a_lo": la,
        "a_hi": ha,
        "share_b": float(rb_),
        "b_lo": lb,
        "b_hi": hb,
        "diff": float(ra_ - rb_),
        "diff_lo": lo,
        "diff_hi": hi,
    }


def wind() -> None:
    res = rs.latest("review3_wind" + SUF)
    by_floor: dict[int, dict] = {}
    for f in res["fleets"]:
        by_floor.setdefault(f["floor"], {})[f["fleet"]] = f
    a1, a2, defs, rec = [], [], [], []
    pairs = (
        (
            "(a) ours 1 d at the duration rule's count minus duration rule",
            ("ours_1d", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "(b) ours 1 d minus ours 3 d, both at the duration rule's count",
            ("ours_1d", "matched:rule_xy"),
            ("ours_3d", "matched:rule_xy"),
        ),
    )
    for floor, fl in sorted(by_floor.items()):
        for lab, a, b in pairs:
            for r in rs.compare(fl, a, b, {"floor_h": floor, "pair": lab}, bins=("all",)):
                a1.append(r)
        # deficit-day share
        tot = {"n": 0, "le2": 0}
        for name, f in fl.items():
            n_def = np.asarray(f["n_def"])
            defs.append({"floor_h": floor, "scope": name, "n_stops": len(n_def), "n_le2_deficit_days": int((n_def <= 2).sum()),
                         "share_le2": float((n_def <= 2).mean()), "c3": f["c3"],
                         "n_dur_le2_days": int((np.asarray(f["dur_days"]) <= 2).sum())})  # fmt: skip
            tot["n"] += len(n_def)
            tot["le2"] += int((n_def <= 2).sum())
        defs.append(
            {
                "floor_h": floor,
                "scope": "pooled",
                "n_stops": tot["n"],
                "n_le2_deficit_days": tot["le2"],
                "share_le2": tot["le2"] / tot["n"],
            }
        )
        # A2
        used = [
            f
            for f in fl
            if all(
                rs.row_of(fl[f], *k).get("ok") is not False
                for k in (("ours_1d", "matched:rule_xy"), ("ours_3d", "matched:rule_xy"))
            )
        ]
        for scope in (*fl, "pooled"):
            sl = used if scope == "pooled" else ([scope] if scope in used else [])
            if not sl:
                continue
            for lab, a, b in (
                ("ours 1 d vs duration rule", ("ours_1d", "matched:rule_xy"), ("rule_xy", "published")),
                ("ours 1 d vs ours 3 d", ("ours_1d", "matched:rule_xy"), ("ours_3d", "matched:rule_xy")),
            ):
                a2.append(
                    {
                        "floor_h": floor,
                        "scope": scope,
                        "pair": lab,
                        "a": a[0],
                        "b": b[0],
                        "fleets_used": ",".join(sl),
                        **ratio_pair(fl, sl, a, b, "lost_after"),
                    }
                )
            for nm in ("ours_1d", "ours_3d", "rule_xy"):
                rem = np.array([v for f in sl for v in fl[f]["remaining_days"][nm] if v is not None], dtype=float)
                nf = sum(len(fl[f]["lost_whole"]) for f in sl)
                rec.append({"floor_h": floor, "scope": scope, "method": nm, "n_stops": nf, "n_detected": len(rem),
                            "median_remaining_days_at_notification": float(np.median(rem)) if len(rem) else np.nan,
                            "mean_remaining_days": float(rem.mean()) if len(rem) else np.nan})  # fmt: skip
    pd.DataFrame(a1).to_csv(OUT / "A1_recall_by_floor.csv", index=False)
    pd.DataFrame(defs).to_csv(OUT / "A1_deficit_days_by_floor.csv", index=False)
    pd.DataFrame(a2).to_csv(OUT / "A2_recoverable_share.csv", index=False)
    pd.DataFrame(rec).to_csv(OUT / "A2_remaining_days.csv", index=False)
    pd.DataFrame(res["a4"]).to_csv(OUT / "A4_wind_raw.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "wind_provenance.csv", index=False)


def pv() -> None:
    res = rs.latest("review3_pv")
    f = pd.DataFrame(res["faults"])
    mt = pd.DataFrame(res["matched"])
    mt.to_csv(OUT / "A3_matched.csv", index=False)
    rec = f.groupby(["fleet", "seed", "method", "match", "kind"])["new_opening"].mean().reset_index()
    rec.to_csv(OUT / "A3_recall_per_run.csv", index=False)
    rows = []
    for mode, label in (
        ("ours_k", "primary: both cuts scaled by k"),
        ("ours_outcut", "sensitivity: only the outage cut moved"),
    ):
        for comp in ("rule_xy", "peers_leloux", "ali_peer_index", "v2021"):
            m = mt[(mt["mode"] == mode.split("_")[1]) & (mt["target"] == comp)]
            okf = sorted(m[m["ok"]]["fleet"])
            for scope in (*sorted(set(mt["fleet"])), "pooled"):
                fl = okf if scope == "pooled" else ([scope] if scope in okf else [])
                if not fl:
                    continue
                for kind in ("step", "ramp", "outage"):

                    def sel(d, fl=fl, kind=kind):
                        return d[d["fleet"].isin(fl) & (d["kind"] == kind)].set_index(["fleet", "seed"])["new_opening"]

                    ra = sel(rec[(rec["method"] == mode) & (rec["match"] == comp)])
                    rb = sel(rec[(rec["method"] == comp) & (rec["match"] == "published")])
                    d = (ra - rb.reindex(ra.index)).to_numpy()
                    mean, lo, hi = tint(d)
                    ta, la, ha = tint(ra.to_numpy())
                    rows.append({"design": label, "competitor": comp, "scope": scope, "fleets_matched_ok": ",".join(fl), "kind": kind, "n_runs": len(d),
                                 "recall_ours": ta, "ours_lo": la, "ours_hi": ha, "recall_comp": float(rb.mean()), "diff": mean, "diff_lo": lo, "diff_hi": hi})  # fmt: skip
        # fleets not matchable
    nm = mt[~mt["ok"]]
    nm.to_csv(OUT / "A3_not_matchable.csv", index=False)
    pub = rec[rec["method"] == "ours_published"].groupby("kind")["new_opening"].agg(["mean"]).reset_index()
    pub.to_csv(OUT / "A3_ours_published_recall.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "A3_pairs.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "pv_provenance.csv", index=False)
    pd.DataFrame(res["a4"]).to_csv(OUT / "A4_pv_raw.csv", index=False)
    pd.DataFrame([{"key": k, "n_open": v} for k, v in res["n_clean_open"].items()]).to_csv(
        OUT / "A3_clean_counts.csv", index=False
    )


def a5() -> None:
    res = rs.latest("review3_a5")
    fl = {"hot2025": res}
    rows = []
    for lab, a, b in (
        (
            "A5a: ours (unfolded) matched to leloux_pub minus leloux_pub (1 d, published)",
            ("ours_unfolded", "matched:leloux_pub"),
            ("leloux_pub", "published"),
        ),
        (
            "A5b: ours folded, re-matched to the duration rule, minus duration rule",
            ("ours_folded", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "reference: P2 as pre-registered (unfolded matched) minus duration rule",
            ("ours_unfolded", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "A5c: detection of the group-event scoring = unfolded matched; minus duration rule (same as reference)",
            ("ours_unfolded", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
    ):
        rows += rs.compare(fl, a, b, {"pair": lab, "run": res["_run"]}, bins=("all",))
    pd.DataFrame(rows).to_csv(OUT / "A5_pairs.csv", index=False)
    pts = []
    for r in res["rows"]:
        m = r["metrics"]
        pts.append({"method": r["method"], "mode": r["mode"], "cut": r["knob"], "ok": r["ok"], "recall": m["recall"], "n_detected": m["n_detected"], "n_episodes": m["n_episodes"],
                    "n_false_exempt": m["n_false_exempt"], "n_false_raw": m["n_false"], "false_per_unit_year_exempt": m["false_rate_exempt"], "false_per_unit_year_raw": m["false_rate_raw"]})  # fmt: skip
    pd.DataFrame(pts).to_csv(OUT / "A5_points.csv", index=False)
    pd.DataFrame(res["once"]).to_csv(OUT / "A5_group_event_counts.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "a5_provenance.csv", index=False)


def a4() -> None:
    rows = rs.latest("review3_wind" + SUF)["a4"] + rs.latest("review3_pv")["a4"]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "A4_standing_indicators.csv", index=False)


if __name__ == "__main__":
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["wind", "pv", "a5", "a4"]
    for w in which:
        {"wind": wind, "pv": pv, "a5": a5, "a4": a4}[w]()
