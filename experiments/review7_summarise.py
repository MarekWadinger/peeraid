# type: ignore
# ruff: noqa: E501
"""Tables of ``review7_prestatement.md`` (D1, D2) into ``results/review7/*.csv`` from the latest clean runs of ``review7_d1_wind``,
``review7_d1_pv``, ``review7_d2`` and the stored ``round4_dev`` / ``round5_dev`` runs. Run: ``uv run python experiments/review7_summarise.py``."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review7"
OUT.mkdir(parents=True, exist_ok=True)
WIND_B = (0.5, 1.0, 2.2, 3.3, 8.0)
PV_B = (0.056, 0.64)
MEASURED_2025 = (
    0.28,
    0.03,
    0.57,
)  # post hoc measured one-day minus three-day gap, Hill of Towie 2025 (as given in the pre-statement)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
latest = rs.latest


def d1_wind() -> None:
    res = latest("review7_d1_wind")
    fl = {f["fleet"]: f for f in res["fleets"]}
    rows, pts = [], []
    for B in WIND_B:
        for other in ("combined", "reflash"):
            r = rs.compare(
                fl,
                ("separate", f"B{B}"),
                (other, f"B{B}"),
                {"budget": B, "pair": f"separate minus {other}"},
                bins=("all",),
            )
            rows += r
    pd.DataFrame(rows).to_csv(OUT / "D1_wind_recall.csv", index=False)
    for B in WIND_B:
        for f, v in fl.items():
            for d in ("separate", "combined", "reflash"):
                r = rs.row_of(v, d, f"B{B}")
                p = r["params"]
                pts.append({"budget": B, "fleet": f, "design": d, "ok": r["ok"], "d_small": p["d_small"], "d_big": p["d_big"], "target": p["target"],
                            "realised": p["realised"], "alert_ok": p["alert_ok"], "alert_target": p["alert_target"], "alert_realised": p["alert_realised"],
                            "n_false_exempt": r["metrics"]["n_false_exempt"], "recall": r["metrics"]["recall"], "n_faults": v["n_episodes"],
                            "n_detected": r["metrics"]["n_detected"], "n_start_open": p["n_start_open"]})  # fmt: skip
    p = pd.DataFrame(pts)
    p.to_csv(OUT / "D1_wind_points.csv", index=False)
    u = p[p["ok"] == True]  # noqa: E712
    t = u.groupby(["budget", "design"])[["n_false_exempt", "n_start_open", "n_faults", "n_detected"]].sum()
    t["share_start_open"] = t["n_start_open"] / t["n_faults"]
    t.to_csv(OUT / "D1_wind_pooled_start_open.csv")
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "D1_wind_provenance.csv", index=False)


def tint(d):
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    h = (
        float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        if len(d) > 1 and d.std(ddof=1) > 0
        else 0.0
    )
    return m, m - h, m + h


def d1_pv() -> None:
    res = latest("review7_d1_pv")
    cuts = pd.DataFrame(res["cuts"])
    cuts["string_years"] = res["string_years"]
    cuts.to_csv(OUT / "D1_pv_cuts.csv", index=False)
    h = pd.DataFrame(res["hits"])
    rows = []
    for B in PV_B:
        per = {}
        for d in ("separate", "combined", "reflash"):
            x = (
                h[(h["budget"] == B) & (h["design"] == d)]
                .groupby("seed")
                .agg(rec=("hit", "mean"), uo=("under_open", "mean"))
            )
            per[d] = x
        for d in ("separate", "combined", "reflash"):
            m, lo, hi = tint(per[d]["rec"])
            uo = float(per[d]["uo"].mean())
            ok = bool(cuts[(cuts["budget"] == B) & (cuts["design"] == d)]["ok"].iloc[0])
            row = {
                "budget": B,
                "design": d,
                "ok": ok,
                "recall": m,
                "lo": lo,
                "hi": hi,
                "share_start_open": uo,
                "n_seeds": len(per[d]),
            }
            if d != "separate":
                dm, dlo, dhi = tint(per["separate"]["rec"].to_numpy() - per[d]["rec"].to_numpy())
                row |= {"sep_minus": dm, "sep_minus_lo": dlo, "sep_minus_hi": dhi}
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "D1_pv_recall.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "D1_pv_provenance.csv", index=False)


def kbin(n: int) -> str:
    return "0-1" if n <= 1 else ("2" if n == 2 else ">=3")


BINS = ("0-1", "2", ">=3")


def rates(faults: list[dict]) -> dict:
    out = {}
    for k in BINS:
        g = [f for f in faults if kbin(f["n_def_c3"]) == k]
        n = len(g)
        out[k] = (n, sum(f["det_1d"] for f in g) / n if n else np.nan, sum(f["det_3d"] for f in g) / n if n else np.nan)
    return out


def predict(r: dict, ks: list[int]) -> float:
    p = {k: sum(kbin(n) == k for n in ks) / len(ks) for k in BINS}
    return sum(p[k] * (r[k][1] - r[k][2]) for k in BINS)


def d2() -> None:
    r5 = latest("round5_dev")
    r4 = latest("round4_dev")
    f5 = {f["fleet"]: f["faults"] for f in r5["fleets"]}
    f4 = {f["fleet"]: f for f in r4["fleets"]}
    mode = "matched_exempt:rule_xy"
    meas = {r["scope"]: r for r in rs.compare(f4, ("ours_1d", mode), ("ours_3d", mode), {}, bins=("all",))}
    # consistency of the two stored runs
    for f in f5:
        e1 = rs.row_of(f4[f], "ours_1d", mode)["episodes"]["det"]
        e3 = rs.row_of(f4[f], "ours_3d", mode)["episodes"]["det"]
        assert [bool(x) for x in e1] == [x["det_1d"] for x in f5[f]] and [bool(x) for x in e3] == [
            x["det_3d"] for x in f5[f]
        ], f
    rows, bins = [], []
    for f in f5:
        oth = [x for g, v in f5.items() if g != f for x in v]
        r = rates(oth)
        own = [x["n_def_c3"] for x in f5[f]]
        pred = predict(r, own)
        m = meas[f]
        rows.append({"target": f"LOFO:{f}", "predicted_gap": pred, "measured_gap": m["diff_a_minus_b"], "lo": m["diff_lo"], "hi": m["diff_hi"],
                     "inside": bool(m["diff_lo"] <= pred <= m["diff_hi"]), "n_faults": len(own)})  # fmt: skip
        for k in BINS:
            bins.append(
                {
                    "target": f"LOFO:{f}",
                    "bin": k,
                    "P_k": sum(kbin(n) == k for n in own) / len(own),
                    "r1": r[k][1],
                    "r3": r[k][2],
                    "n_train": r[k][0],
                }
            )
    allr = rates([x for v in f5.values() for x in v])
    h24 = [x["n_def_c3"] for x in f5["hot"] if x["onset"].startswith("2024")]
    d2r = latest("review7_d2")
    h25 = [s["n_def_c3"] for s in d2r["stops"]]
    lo, hi = MEASURED_2025[1:]
    for name, ks in (("ex_ante_2025:P(k) from 2024", h24), ("sensitivity_2025:P(k) from 2025", h25)):
        pred = predict(allr, ks)
        rows.append(
            {
                "target": name,
                "predicted_gap": pred,
                "measured_gap": MEASURED_2025[0],
                "lo": lo,
                "hi": hi,
                "inside": bool(lo <= pred <= hi),
                "n_faults": len(ks),
            }
        )
        for k in BINS:
            bins.append(
                {
                    "target": name,
                    "bin": k,
                    "P_k": sum(kbin(n) == k for n in ks) / len(ks),
                    "r1": allr[k][1],
                    "r3": allr[k][2],
                    "n_train": allr[k][0],
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "D2_prediction.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT / "D2_bins.csv", index=False)
    pd.DataFrame(
        [{"run_round5": r5["_run"], "run_round4": r4["_run"], "run_d2": d2r["_run"], "commit_d2": d2r["_commit"]}]
    ).to_csv(OUT / "D2_provenance.csv", index=False)


if __name__ == "__main__":
    import sys

    for fn in sys.argv[1:] or ["d1_wind", "d1_pv", "d2"]:
        globals()[fn]()
