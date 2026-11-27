# type: ignore
# ruff: noqa: E501
"""Tables of the round-5 analyses M1-M4 into ``results/review/M*.csv`` (``research/results/review_round5.md``). POST HOC, EXPLORATORY.

Reads the latest clean runs of ``round5_dev`` and ``round5_m4``. Intervals: unit x month paired bootstrap, 2000 draws, seed 0
(``review_summarise.boot``). Run: ``uv run python experiments/round5_summarise.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "review"
WIND = ("hot", "penmanshiel", "kelmarsh")
CAL = {"2": (2, 2), "3-6": (3, 6), ">=7": (7, 10**9)}
DEF = {"0-1": (0, 1), "2": (2, 2), ">=3": (3, 10**9)}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")


def item(f):
    r1 = next(r for r in f["rows"] if r["method"] == "ours_1d")
    r3 = next(r for r in f["rows"] if r["method"] == "ours_3d")
    it = rs._item(f, r1, r3, "units_n", "months")
    return it


def m1(d, out: str = "M1_deficit_day_bins.csv"):
    fl = {f["fleet"]: f for f in d["fleets"]}
    for f in fl.values():
        f["units_n"] = list(range(f["n_units"]))
    rows = []
    for scope in (*WIND, "pooled"):
        names = WIND if scope == "pooled" else (scope,)
        its = []
        for n in names:
            it = item(fl[n])
            it["ndef"] = np.array([x["n_def_c3"] for x in fl[n]["faults"]])
            its.append(it)
        for kind, bins in (("deficit_days_c3", DEF), ("calendar_days", CAL), ("deficit_days_c3_ge3_by_calendar", None)):
            if bins is None:
                continue
            for bn, (lo, hi) in bins.items():
                if kind == "deficit_days_c3":

                    def mk(it, lo=lo, hi=hi):
                        return (it["ndef"] >= lo) & (it["ndef"] <= hi)

                    r = rs.boot(its, "all", mk)
                else:
                    r = rs.boot(its, bn, None)
                rows.append({"scope": scope, "bin_kind": kind, "bin": bn, "n_faults": r["n"], "recall_1d": r["recall_a"], "recall_3d": r["recall_b"],
                             "diff_1d_minus_3d": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"]})  # fmt: skip
        for cb in CAL:  # cross-tab
            for bn, (lo, hi) in DEF.items():

                def mk(it, lo=lo, hi=hi):
                    return (it["ndef"] >= lo) & (it["ndef"] <= hi)

                r = rs.boot(its, cb, mk)
                rows.append({"scope": scope, "bin_kind": f"cross:calendar={cb}", "bin": f"deficit={bn}", "n_faults": r["n"], "recall_1d": r["recall_a"], "recall_3d": r["recall_b"],
                             "diff_1d_minus_3d": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"]})  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(OUT / out, index=False)
    return df


def m2(d, stored):
    rows, allttd, tot = [], [], dict(n_open=0, n_false=0, n_false_exempt=0, n_det=0, n_ep=0, uy=0.0)
    for f in d["fleets"]:
        r = next(x for x in f["rows"] if x["method"] == "leloux_pub")
        m = r["metrics"]
        ttd = np.asarray(r["episodes"]["ttd"])
        dd = ttd[ttd >= 0]
        allttd.append(dd)
        for k, v in (
            ("n_open", m["n_open"]),
            ("n_false", m["n_false"]),
            ("n_false_exempt", m["n_false_exempt"]),
            ("n_det", m["n_detected"]),
            ("n_ep", m["n_episodes"]),
            ("uy", m["unit_years"]),
        ):
            tot[k] += v
        rows.append({"scope": f["fleet"], "fa_per_unit_year": m["false_rate_exempt"], "recall": m["recall"], "precision": (m["n_open"] - m["n_false"]) / m["n_open"],
                     "delay_median": float(np.median(dd)), "delay_p90": float(np.percentile(dd, 90)), "n_open": int(m["n_open"]), "n_false_raw": int(m["n_false"]),
                     "n_false_exempt": int(m["n_false_exempt"]), "n_detected": int(m["n_detected"]), "n_faults": int(m["n_episodes"]), "unit_years": m["unit_years"],
                     "precision_metric_field": m["precision"], "delay_median_metric_field": m["ttd_median"], "delay_p90_metric_field": m["ttd_p90"]})  # fmt: skip
    dd = np.concatenate(allttd)
    rows.append({"scope": "pooled", "fa_per_unit_year": tot["n_false_exempt"] / tot["uy"], "recall": tot["n_det"] / tot["n_ep"], "precision": (tot["n_open"] - tot["n_false"]) / tot["n_open"],
                 "delay_median": float(np.median(dd)), "delay_p90": float(np.percentile(dd, 90)), "n_open": int(tot["n_open"]), "n_false_raw": int(tot["n_false"]),
                 "n_false_exempt": int(tot["n_false_exempt"]), "n_detected": int(tot["n_det"]), "n_faults": int(tot["n_ep"]), "unit_years": tot["uy"]})  # fmt: skip
    df = pd.DataFrame(rows)
    # check against B_on_delay.csv (the 'B1 ours_1d vs Leloux n=1' rows carry leloux fa via recall_b; recall_b is leloux recall)
    b = pd.read_csv(OUT / "B_on_delay.csv")
    b = b[(b["pair"].str.contains("Leloux n=1")) & (b["bin"] == "all")]
    for _, r in b.iterrows():
        sc = r["scope"]
        mine = df[df["scope"] == sc]
        if len(mine):
            assert abs(mine["recall"].iloc[0] - r["recall_b"]) < 1e-9, (sc, mine["recall"].iloc[0], r["recall_b"])
    df.to_csv(OUT / "M2_leloux_pub_published.csv", index=False)
    return df


def m3(d):
    rows = []
    for f in d["fleets"]:
        for x in f["faults"]:
            if x["miss_class_l4"] == "iii_x_above_cut":
                rows.append({"fleet": f["fleet"], **x})
    df = pd.DataFrame(rows)
    out = []
    classes = ["a_removed_days_rest_partly_down", "b_all_days_partly_down", "c_low_baseline", "d_other"]
    for scope in (*WIND, "pooled"):
        g = df if scope == "pooled" else df[df["fleet"] == scope]
        r = {"scope": scope, "n_class_iii": len(g)}
        for c in classes:
            r[c] = int((g["m3_class"] == c).sum())
            r[f"{c}_median_min_share"] = (
                float(g.loc[g["m3_class"] == c, "min_share_in_w"].median()) if (g["m3_class"] == c).any() else np.nan
            )
        out.append(r)
    o = pd.DataFrame(out)
    o.to_csv(OUT / "M3_class_iii_subclasses.csv", index=False)
    df.to_csv(OUT / "M3_class_iii_faults.csv", index=False)
    return o, df


def m4(r):
    rows = []
    for x in r["rows"]:
        rows.append(
            {
                "kind": x["kind"],
                "unit": x["unit"],
                "start": x["start"],
                "end": x["end"],
                "n_periods": x["n_periods"],
                "label_class": x["label_class"],
                **x["values"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "M4_cluster_causes.csv", index=False)
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = rs.latest("round5_dev")
    r = rs.latest("round5_m4")
    prov = pd.DataFrame([{"run": d["_run"], "commit": d["_commit"]}, {"run": r["_run"], "commit": r["_commit"]}])
    prov.to_csv(OUT / "M_provenance.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(m1(d).round(3).to_string())
    print(m2(d, None).round(4).to_string())
    o, df = m3(d)
    print(o.round(3).to_string())
    print(m4(r).round(3).to_string())
    d22 = rs.latest("round5_dev_b22")  # the same bins at R1's 2.2 exempt false alarms per turbine-year (post hoc)
    print(d22["_run"], d22["_commit"])
    print(m1(d22, "M1_deficit_day_bins_b22.csv").round(3).to_string())


if __name__ == "__main__":
    main()
