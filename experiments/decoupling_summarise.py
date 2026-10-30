# type: ignore
# ruff: noqa: E501, B023
"""Tables of ``decoupling_prestatement.md`` into ``results/decoupling/*.csv`` from the latest clean runs of ``decoupling_pv`` and
``decoupling_wind`` (E1, E2, E3, E5; E4 is ``decoupling_e4.py``). PV: recall per (fleet, seed), paired differences, t interval over
the (fleet, seed) pairs (the convention of review analysis F) and a percentile bootstrap over the same pairs (2000 draws).
Wind: unit x month paired bootstrap of ``review_summarise.compare`` (2000 draws). Run: ``uv run python experiments/decoupling_summarise.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from anomalydetection.blockboot import percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "decoupling"
N_BOOT = 2000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
latest = rs.latest


def tint(d: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    if len(d) < 2 or d.std(ddof=1) == 0:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return m, m - h, m + h


def boot_pairs(d: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


# --- E1 ---------------------------------------------------------------------------------------------------------------


def e1() -> None:
    res = latest("decoupling_pv")
    f = pd.DataFrame(res["faults"])
    mt = pd.DataFrame(res["matched"])
    mt.to_csv(OUT / "E1_matched.csv", index=False)
    f["joint_kind"] = f["kind"].isin(["masked_outage", "step", "outage"])
    # per (fleet, seed, method, match, kind) recall
    rec = (
        f.groupby(["fleet", "seed", "method", "match", "kind"])[
            ["hit", "hit_manuscript", "hit_outage_type", "under_open"]
        ]
        .mean()
        .reset_index()
    )
    j = (
        f[f["joint_kind"]]
        .groupby(["fleet", "seed", "method", "match"])[["hit"]]
        .mean()
        .reset_index()
        .assign(kind="joint")
    )
    rec = pd.concat([rec, j], ignore_index=True)
    summ = (
        rec.groupby(["method", "match", "kind"])[["hit", "hit_manuscript", "hit_outage_type", "under_open"]]
        .mean()
        .reset_index()
    )
    summ.to_csv(OUT / "E1_recall.csv", index=False)
    rec.to_csv(OUT / "E1_recall_per_seed.csv", index=False)

    def okfleets(method: str, target: str) -> set[str]:
        """Fleets where ours' match to ``target`` is within 0.8-1.25 (competitor rows and k = 1 need no match)."""
        if target == "published":
            return set(res["n_eligible"])
        m = mt[(mt["method"] == method) & (mt["target"] == target)]
        return set(m[m["ok"]]["fleet"])

    pairs = [  # label, role, (method, match) of a, (method, match) of b
        ("dec vs comb, common target = dec at k=1 (E1-P primary)", "E1-P", ("dec", "published"), ("comb", "dec")),
        ("dec vs duration rule, ours at its count (E1-P primary)", "E1-P", ("dec", "dur"), ("dur", "published")),
        ("dec vs comb, common target = duration count", "sensitivity", ("dec", "dur"), ("comb", "dur")),
        (
            "dec vs comb, only the outage cut moved (dec target)",
            "sensitivity",
            ("dec", "published"),
            ("comb_outcut", "dec"),
        ),
        (
            "dec vs comb+reflash, common target = dec at k=1",
            "reported (added after pre-statement)",
            ("dec", "published"),
            ("reflash", "dec"),
        ),
        (
            "dec vs comb+reflash, common target = duration count",
            "reported (added after pre-statement)",
            ("dec", "dur"),
            ("reflash", "dur"),
        ),
        ("dec vs comb, common target = Ali count", "reported", ("dec", "ali"), ("comb", "ali")),
        ("dec vs comb, common target = Leloux 1 d count", "reported", ("dec", "lel1"), ("comb", "lel1")),
        ("dec vs Leloux 1 d, ours at its count", "reported", ("dec", "lel1"), ("lel1", "published")),
        ("dec vs Ali peer index, ours at its count", "reported", ("dec", "ali"), ("ali", "published")),
    ]
    rows = []
    for lab, role, a, b in pairs:
        # a and b may have a method-level match to check
        fl = okfleets(a[0], a[1] if a[1] != "published" else "published")
        if b[0] in ("comb", "reflash", "comb_outcut"):
            tgt = b[1]
            fl &= okfleets(b[0], tgt)
        for kind in ("masked_outage", "masked_step", "outage", "step", "joint"):
            for scope in (*sorted(fl), "pooled"):
                sel = (
                    (lambda d: d[d["fleet"].isin(fl)]) if scope == "pooled" else (lambda d, s=scope: d[d["fleet"] == s])
                )
                ra = sel(rec[(rec["method"] == a[0]) & (rec["match"] == a[1]) & (rec["kind"] == kind)]).set_index(
                    ["fleet", "seed"]
                )["hit"]
                rb = sel(rec[(rec["method"] == b[0]) & (rec["match"] == b[1]) & (rec["kind"] == kind)]).set_index(
                    ["fleet", "seed"]
                )["hit"]
                d = (ra - rb.reindex(ra.index)).to_numpy()
                if not len(d):
                    continue
                m, lo, hi = tint(d)
                blo, bhi = boot_pairs(d)
                rows.append({"pair": lab, "role": role, "kind": kind, "scope": scope, "fleets_ok": ",".join(sorted(fl)), "n_pairs": len(d),
                             "recall_a": float(ra.mean()), "recall_b": float(rb.mean()), "diff": m, "t_lo": lo, "t_hi": hi,
                             "boot_lo": blo, "boot_hi": bhi})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "E1_pairs.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "E1_provenance.csv", index=False)


# --- wind -------------------------------------------------------------------------------------------------------------


def wind() -> dict:
    res = latest("decoupling_wind")
    return {f["fleet"]: f for f in res["fleets"]} | {"_run": res["_run"], "_commit": res["_commit"]}


def e2(W: dict) -> None:
    fl = {k: v for k, v in W.items() if not k.startswith("_")}
    rows = []
    # 2.1 share of fault stops that start under an open duration-rule alarm
    tot_n = tot_s = 0
    for k, v in fl.items():
        r = rs.row_of(v, "rule_xy", "published")
        n, s = r["params"]["n_start_open"], v["n_episodes"]
        tot_n, tot_s = tot_n + n, tot_s + s
        rows.append(
            {
                "measure": "share of fault stops starting under an open duration-rule alarm",
                "scope": k,
                "n": n,
                "of": s,
                "value": n / s,
            }
        )
    lo, hi = stats.binomtest(int(tot_n), int(tot_s)).proportion_ci(method="wilson")[:2]
    rows.append({"measure": "share of fault stops starting under an open duration-rule alarm", "scope": "pooled", "n": tot_n, "of": tot_s,
                 "value": tot_n / tot_s, "lo": lo, "hi": hi, "note": "Wilson interval, faults treated as independent"})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "E2_start_under_open.csv", index=False)
    c = rs.compare(
        fl,
        ("rule_xy_major", "matched:rule_xy"),
        ("rule_xy", "published"),
        {"pair": "E2: major channel alone (matched to the full stream's count) minus full stream"},
        bins=("all",),
    )
    c2 = rs.compare(
        fl,
        ("rule_xy_major", "published"),
        ("rule_xy", "published"),
        {"pair": "context: major channel alone at published minus full stream"},
        bins=("all",),
    )
    pd.DataFrame(c + c2).to_csv(OUT / "E2_major_only.csv", index=False)


def e3(W: dict) -> None:
    fl = {k: v for k, v in W.items() if not k.startswith("_")}
    rows = []
    for lab, a, b in (
        (
            "E3: decoupled minus combined (both scaled by k, matched to the duration rule's count)",
            ("decoupled", "matched:rule_xy"),
            ("combined", "matched:rule_xy"),
        ),
        (
            "E3 variant (added after pre-statement): decoupled minus combined+reflash",
            ("decoupled", "matched:rule_xy"),
            ("combined_reflash", "matched:rule_xy"),
        ),
        (
            "E3 context: combined+reflash minus combined",
            ("combined_reflash", "matched:rule_xy"),
            ("combined", "matched:rule_xy"),
        ),
        (
            "E3 context: decoupled minus duration rule (published)",
            ("decoupled", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "E3 context at published cuts: decoupled minus combined (k = 1)",
            ("decoupled", "published"),
            ("combined", "published"),
        ),
    ):
        rows += rs.compare(fl, a, b, {"pair": lab}, bins=("all",))
    pd.DataFrame(rows).to_csv(OUT / "E3_combined_vs_decoupled.csv", index=False)
    # start-under-open of the matched rows
    r2 = []
    for k, v in fl.items():
        for m in ("combined", "decoupled", "combined_reflash"):
            r = rs.row_of(v, m, "matched:rule_xy")
            r2.append({"fleet": k, "method": m, "k": r["knob"], "ok": r["ok"], "target": r["params"]["target_false_exempt"], "realised": r["params"]["realised_false_exempt"],
                       "recall": r["metrics"]["recall"], "n_start_open": r["params"]["n_start_open"], "n_faults": v["n_episodes"]})  # fmt: skip
    pd.DataFrame(r2).to_csv(OUT / "E3_matched_points.csv", index=False)


def e5(W: dict) -> None:
    fl = {k: v for k, v in W.items() if not k.startswith("_")}
    pairs = (
        (
            "ours 1 d matched to duration rule vs duration rule",
            ("ours_1d", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "ours 1 d matched to Leloux 1 d vs Leloux 1 d",
            ("ours_1d", "matched:leloux_pub"),
            ("leloux_pub", "published"),
        ),
        (
            "ours 1 d vs our 3-day variant, both at the duration rule's count",
            ("ours_1d", "matched:rule_xy"),
            ("ours_3d", "matched:rule_xy"),
        ),
    )
    rows = []
    for lab, a, b in pairs:
        used = [
            f for f in fl if rs.row_of(fl[f], *a).get("ok") is not False and rs.row_of(fl[f], *b).get("ok") is not False
        ]
        for scope in (*fl, "pooled"):
            sl = used if scope == "pooled" else ([scope] if scope in used else [])
            if not sl:
                continue
            num, den, unit, month, us, ms = [], [], [], [], [], []
            uo = mo = 0
            for i, f in enumerate(sl):
                ea, eb = rs.row_of(fl[f], *a)["episodes"], rs.row_of(fl[f], *b)["episodes"]
                w = np.asarray(fl[f]["lost_energy"], dtype=float)
                det = np.column_stack([ea["det"], eb["det"]]).astype(float)
                num.append(det * w[:, None])
                den.append(w)
                unit.append(np.asarray(ea["u"], dtype=int) + uo)
                month.append(np.asarray(ea["m"], dtype=int) + mo)
                us += [i] * len(fl[f]["units"])
                ms += [i] * len(fl[f]["months"])
                uo += len(fl[f]["units"])
                mo += len(fl[f]["months"])
            num, den, unit, month = np.vstack(num), np.concatenate(den), np.concatenate(unit), np.concatenate(month)
            d = two_way_ratio(
                num,
                den,
                unit,
                month,
                stratified_counts(np.array(us), N_BOOT, seed=0),
                stratified_counts(np.array(ms), N_BOOT, seed=1),
            )
            diff = d[:, 0] - d[:, 1]
            lo, hi = percentile_interval(diff)
            rows.append({"pair": lab, "scope": scope, "fleets_used": ",".join(sl), "n_faults": len(den), "ewr_a": float(num[:, 0].sum() / den.sum()),
                         "ewr_b": float(num[:, 1].sum() / den.sum()), "diff": float(num[:, 0].sum() / den.sum() - num[:, 1].sum() / den.sum()), "lo": lo, "hi": hi})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "E5_energy_weighted.csv", index=False)


def e4() -> None:
    res = latest("decoupling_e4")
    fl = {"hot2025": res}
    rows = []
    for lab, a, b in (
        (
            "P2 as pre-registered (unfolded): ours matched minus rule_xy",
            ("ours_unfolded", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "P2 with folding on (first opening kept): ours matched minus rule_xy",
            ("ours_folded", "matched:rule_xy"),
            ("rule_xy", "published"),
        ),
        ("published cut: folded minus unfolded", ("ours_folded", "published"), ("ours_unfolded", "published")),
    ):
        rows += rs.compare(fl, a, b, {"pair": lab, "run": res["_run"]}, bins=("all",))
    pd.DataFrame(rows).to_csv(OUT / "E4_withheld_folded.csv", index=False)
    pd.DataFrame(
        [
            {
                k: res[k]
                for k in (
                    "n_events",
                    "n_folded_openings",
                    "n_dropped_outage_openings",
                    "n_outage_openings",
                    "n_episodes",
                )
            }
        ]
    ).to_csv(OUT / "E4_folding_counts.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    e1()
    W = wind()
    e2(W)
    e3(W)
    e5(W)
    e4()
    pd.DataFrame([{"wind_run": W["_run"], "wind_commit": W["_commit"]}]).to_csv(
        OUT / "wind_provenance.csv", index=False
    )
