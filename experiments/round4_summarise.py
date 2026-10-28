# type: ignore
# ruff: noqa: E501
"""Tables of the round-4 analyses L1-L9 into ``results/review/L_*.csv`` (``research/results/review_round4.md``).

Reads the latest clean runs of ``round4_dev``, ``round4_withheld``, ``round4_false_outages``, ``round4_eswa_pv`` and the stored
``review_pv_*``, ``types_pv_opta``, ``journal_case_final`` runs. Intervals: unit x month paired bootstrap, 2000 draws (``review_summarise.boot``).
Run: ``uv run python experiments/round4_summarise.py``. POST HOC, EXPLORATORY.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "results" / "review"
WIND = ("hot", "penmanshiel", "kelmarsh")
COMP = ("rule_xy", "leloux_pub", "peers_leloux", "v2021")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
latest = rs.latest
prov: list[dict] = []


def src(res):
    prov.append({"run": res["_run"], "commit": res["_commit"]})
    return res


def ep_item(fl, a, b, extra_mask=None):
    ea, eb = a["episodes"], b["episodes"]
    assert ea["u"] == eb["u"] and ea["dur"] == eb["dur"]
    return {"det": np.column_stack([ea["det"], eb["det"]]), "dur": ea["dur"], "u": ea["u"], "m": ea["m"],
            "nu": len(fl["units"]), "nm": len(fl["months"])}  # fmt: skip


def l1() -> pd.DataFrame:
    w = src(latest("round4_withheld"))
    rows = {(r["method"], r["mode"]): r for r in w["rows"]}
    onset = np.array([e["onset"] for e in w["scored_episodes"]])
    out = []
    for lab, a, b in (
        (
            "ours_1d matched to rule_xy minus rule_xy published",
            ("ours_1d", "matched_exempt:rule_xy"),
            ("rule_xy", "published"),
        ),
        (
            "ours_1d minus ours_3d, both matched to rule_xy",
            ("ours_1d", "matched_exempt:rule_xy"),
            ("ours_3d", "matched_exempt:rule_xy"),
        ),
        (
            "ours_1d minus ours_3d, both at the published cut 0.5 (different counts)",
            ("ours_1d", "published"),
            ("ours_3d", "published"),
        ),
    ):
        it = ep_item(w, rows[a], rows[b])
        for scope, mk in (
            ("all 29", None),
            ("without the 9 faults starting 2025-10-03", lambda i: onset != "2025-10-03"),
        ):
            for bn in ("all", "2", "3-6", ">=7"):
                r = rs.boot([it], bn, mk)
                out.append({"pair": lab, "scope": scope, "bin": bn, "n_faults": r["n"], "recall_a": r["recall_a"], "recall_b": r["recall_b"],
                            "diff_a_minus_b": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"],
                            "false_exempt_a": rows[a]["metrics"]["n_false_exempt"], "false_exempt_b": rows[b]["metrics"]["n_false_exempt"],
                            "cut_a": rows[a]["knob"], "cut_b": rows[b]["knob"], "match_ok_a": rows[a]["ok"], "match_ok_b": rows[b]["ok"], "source": w["_run"]})  # fmt: skip
    return pd.DataFrame(out)


def dev_run():
    d = src(latest("round4_dev"))
    return {f["fleet"]: f for f in d["fleets"]}, d


def l3(fl) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = []
    for kind in ("exempt", "raw", "total"):
        for comp in COMP:
            if kind == "exempt" and comp != "rule_xy":
                continue
            pairs.append(
                (f"ours_1d matched on {kind} vs {comp}", ("ours_1d", f"matched_{kind}:{comp}"), (comp, "published"))
            )
    for kind in ("exempt", "raw", "total"):
        pairs.append(
            (
                f"ours_1d minus ours_3d, both matched on {kind} to rule_xy",
                ("ours_1d", f"matched_{kind}:rule_xy"),
                ("ours_3d", f"matched_{kind}:rule_xy"),
            )
        )
    for kind in ("raw", "total"):
        for comp in ("leloux_pub", "v2021"):
            pairs.append(
                (
                    f"ours_1d minus ours_3d, both matched on {kind} to {comp}",
                    ("ours_1d", f"matched_{kind}:{comp}"),
                    ("ours_3d", f"matched_{kind}:{comp}"),
                )
            )
    rows = []
    for lab, a, b in pairs:
        rows += rs.compare(fl, a, b, {"pair": lab, "a": "|".join(a), "b": "|".join(b)})
    cnt = []
    for f in WIND:
        for r in fl[f]["rows"]:
            if r["mode"].startswith("matched_"):
                p = r["params"]
                cnt.append({"fleet": f, "method": r["method"], "mode": r["mode"], "cut": r["knob"], "ok": r["ok"], "target": p["target"], "realised": p["realised"],
                            "realised_total": p["realised_total"], "realised_raw": p["realised_raw"], "realised_exempt": p["realised_exempt"],
                            "recall": r["metrics"]["recall"], "n_detected": r["metrics"]["n_detected"], "n_faults": r["metrics"]["n_episodes"]})  # fmt: skip
        for r in fl[f]["rows"]:
            if r["mode"] == "published":
                cnt.append({"fleet": f, "method": r["method"], "mode": "published", "target": np.nan, "realised_total": r["metrics"]["n_open"],
                            "realised_raw": r["metrics"]["n_false"], "realised_exempt": r["metrics"]["n_false_exempt"], "recall": r["metrics"]["recall"],
                            "n_detected": r["metrics"]["n_detected"], "n_faults": r["metrics"]["n_episodes"]})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(cnt)


def l4_l8(fl) -> tuple[pd.DataFrame, pd.DataFrame]:
    l4, l8 = [], []
    for key in ("ours_1d|matched_exempt:rule_xy", "ours_1d|published"):
        for scope in (*WIND, "pooled"):
            fs = list(WIND) if scope == "pooled" else [scope]
            F = [x for f in fs for x in fl[f]["faults"][key]]
            miss = [x for x in F if not x["detected"]]
            det = [x for x in F if x["detected"]]
            if key.endswith("rule_xy"):
                row = {"setting": key, "scope": scope, "n_faults": len(F), "n_missed": len(miss)}
                for k in ("i_open_at_onset", "ii_no_valid_day", "iii_x_above_cut", "iv_other"):
                    row[k] = sum(x["miss_class"] == k for x in miss)
                l4.append(row)
            bef = [x for x in det if x["open_before_end"]]
            rem = [x["remaining_days"] for x in bef]
            allrem = [x["remaining_days"] if x["open_before_end"] else 0 for x in det]
            l8.append({"setting": key, "scope": scope, "n_faults": len(F), "n_credited": len(det), "n_open_on_or_before_end": len(bef),
                       "n_in_tail_end_plus_1_to_2": len(det) - len(bef), "share_before_end": len(bef) / len(det) if det else np.nan,
                       "median_remaining_days_before_end": float(np.median(rem)) if rem else np.nan,
                       "mean_remaining_days_before_end": float(np.mean(rem)) if rem else np.nan,
                       "median_remaining_days_tail_as_0": float(np.median(allrem)) if allrem else np.nan,
                       "share_open_on_onset_day": float(np.mean([x["first_open"] == x["onset"] for x in det])) if det else np.nan})  # fmt: skip
    return pd.DataFrame(l4), pd.DataFrame(l8)


def l7_l9(fl, w) -> tuple[pd.DataFrame, pd.DataFrame]:
    l7, l9 = [], []
    get = lambda f, m, mo: fl[f]["folded_row"] if m == "folded" else rs.row_of(fl[f], m, mo)  # noqa: E731
    for scope in (*WIND, "pooled"):
        fs = list(WIND) if scope == "pooled" else [scope]
        wl = [fl[f]["workload"] for f in fs]
        uy = sum(x["unit_years"] for x in wl)
        row = {"scope": scope, "unit_years": uy, "folded_outage_openings": sum(x["n_folded_outage"] for x in wl),
               "folded_outage_in_labelled_fault": sum(x["n_folded_outage_in_fault"] for x in wl),
               "folded_persistent_openings": sum(x["n_folded_persistent"] for x in wl), "events": sum(x["n_events"] for x in wl),
               "outage_openings_unfolded": sum(x["n_outage_open"] for x in wl)}  # fmt: skip
        pub = [rs.row_of(fl[f], "ours_1d", "published") for f in fs]
        fol = [fl[f]["folded_row"] for f in fs]
        row |= {"false_exempt_unfolded": sum(r["metrics"]["n_false_exempt"] for r in pub), "false_exempt_folded_strict": sum(r["metrics"]["n_false_exempt"] for r in fol),
                "false_exempt_folded_lenient": sum(fl[f]["folded_lenient"]["false_exempt_lenient"] for f in fs),
                "openings_unfolded": sum(r["metrics"]["n_open"] for r in pub), "openings_folded": sum(r["metrics"]["n_open"] for r in fol)}  # fmt: skip
        row |= {"false_exempt_per_ty_unfolded": row["false_exempt_unfolded"] / uy, "false_exempt_per_ty_folded_strict": row["false_exempt_folded_strict"] / uy,
                "false_exempt_per_ty_folded_lenient": row["false_exempt_folded_lenient"] / uy}  # fmt: skip
        cmp = rs.compare(fl, ("folded", "x"), ("ours_1d", "published"), {}, bins=("all",), fleet_rows=get)
        r = next(x for x in cmp if x["scope"] == scope)
        row |= {"recall_unfolded": r["recall_b"], "recall_folded_strict": r["recall_a"], "recall_diff_folded_minus_unfolded": r["diff_a_minus_b"],
                "diff_lo": r["diff_lo"], "diff_hi": r["diff_hi"], "n_faults": r["n_faults"]}  # fmt: skip
        l7.append(row)
    items = {f: fl[f]["workload"] for f in WIND} | {"withheld_hot_2025": w["workload"]}
    for name, x in items.items():
        uy, days = x["unit_years"], x["n_mon_days"]
        fy, fw = days / 365.25, days / 7
        l9.append({"fleet": name, "unit_years": uy, "monitored_days": days, "data_alarm_openings": x["n_data_alarms"], "data_alarm_units": x["n_data_units"],
                   "data_alarms_per_ty": x["n_data_alarms"] / uy, "data_alarms_per_farm_week": x["n_data_alarms"] / fw,
                   "slow_loss_report_lines": x["n_slow_report_lines"], "slow_loss_units": x["n_slow_units"], "slow_loss_lines_per_ty": x["n_slow_report_lines"] / uy,
                   "slow_loss_months": x["n_slow_months"], "fleet_wide_events": x["n_events"], "events_per_farm_year": x["n_events"] / fy,
                   "outage_openings_per_ty": x["n_outage_open"] / uy, "persistent_openings_per_ty": x["n_persistent_open"] / uy})  # fmt: skip
    return pd.DataFrame(l7), pd.DataFrame(l9)


def l2() -> pd.DataFrame:
    res = src(latest("round4_false_outages"))
    rows = []
    for f in res["fleets"]:
        n = f["n_false_exempt"]
        for k, v in f["classes"].items():
            rows.append(
                {
                    "fleet": f["fleet"],
                    "item": "class",
                    "name": k,
                    "count": v,
                    "share": v / n,
                    "per_unit_year": v / f["unit_years"],
                    "n_false_exempt": n,
                }
            )
        for s, cl in f["low_wind_sensitivity"].items():
            for k, v in cl.items():
                if k in (
                    "a_fault_stop_under_1d",
                    "b_other_stop_not_exempt",
                    "e_low_wind",
                    "f_local_wind_deficit",
                    "g_unexplained",
                    "h_baseline_offset",
                ):
                    rows.append(
                        {
                            "fleet": f["fleet"],
                            "item": f"sensitivity low-wind cut {s}",
                            "name": k,
                            "count": v,
                            "share": v / n,
                            "n_false_exempt": n,
                        }
                    )
        for k, v in f["margins"].items():
            rows.append({"fleet": f["fleet"], "item": "margin", "name": k, "value": v, "n_false_exempt": n})
        for k, v in f["dispersion"].items():
            rows.append({"fleet": f["fleet"], "item": "dispersion", "name": k, "value": v, "n_false_exempt": n})
        rows.append({"fleet": f["fleet"], "item": "counts", "name": "n_openings", "value": f["n_openings"]})
        rows.append({"fleet": f["fleet"], "item": "counts", "name": "n_false_raw", "value": f["n_false_raw"]})
        rows.append({"fleet": f["fleet"], "item": "counts", "name": "unit_years", "value": f["unit_years"]})
    return pd.DataFrame(rows)


def l5() -> pd.DataFrame:
    e = src(latest("round4_eswa_pv"))
    ours = pd.concat([pd.DataFrame(src(latest(f"review_pv_{f}"))["faults"]) for f in ("9069", "7333")])
    ours = ours[ours["method"] == "ours"]
    ref = pd.DataFrame(e["faults"])
    allf = pd.concat([ref, ours.drop(columns=["depth", "duration"])])
    pair = allf.groupby(["method", "kind", "fleet", "seed"])[["detected", "new_opening"]].mean().reset_index()
    rows = []
    for (m, k), g in pair.groupby(["method", "kind"]):
        for rule, col in (("existing", "detected"), ("strict_new_opening", "new_opening")):
            rows.append(
                {
                    "method": m,
                    "kind": k,
                    "rule": rule,
                    "mean": g[col].mean(),
                    "sd": g[col].std(ddof=1),
                    "n_pairs": len(g),
                    "n_faults": int(len(allf[(allf["method"] == m) & (allf["kind"] == k)])),
                }
            )
    t = pd.DataFrame(rows)
    d = []
    for m in ("safeband", "safeband_deficit"):
        for k in ("outage", "step", "ramp"):
            for rule, col in (("existing", "detected"), ("strict_new_opening", "new_opening")):
                a = pair[(pair["method"] == "ours") & (pair["kind"] == k)].set_index(["fleet", "seed"])[col]
                b = pair[(pair["method"] == m) & (pair["kind"] == k)].set_index(["fleet", "seed"])[col]
                x = (a - b).dropna().to_numpy()
                h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                d.append(
                    {
                        "method": f"ours minus {m}",
                        "kind": k,
                        "rule": rule,
                        "mean": x.mean(),
                        "sd": x.std(ddof=1),
                        "n_pairs": len(x),
                        "ci_lo": x.mean() - h,
                        "ci_hi": x.mean() + h,
                    }
                )
    return pd.concat([t, pd.DataFrame(d)], ignore_index=True)


def l6() -> pd.DataFrame:
    res = src(latest("types_pv_opta"))
    rows = []
    for c in res["clean"]:
        uy = c["unit_years"]
        rows.append({"fleet": c["fleet"], "kind": "PVDAQ clean fleet", "units": c["n_units"], "unit_years": uy, "outage_openings": c["n_outage"], "outage_per_uy": c["n_outage"] / uy,
                     "persistent_openings": c["n_persistent"], "persistent_per_uy": c["n_persistent"] / uy, "both_per_uy": (c["n_outage"] + c["n_persistent"]) / uy,
                     "slow_report_lines": c["n_report_lines"], "slow_lines_per_uy": c["n_report_lines"] / uy, "events": c["n_events"], "folded_openings": c["n_folded"]})  # fmt: skip
    cs = src(latest("journal_case_final"))
    r = next(x for x in cs["rows"] if x["method"] == "ours")
    t, uy = r["types"], r["metrics"]["unit_years"]
    rows.append({"fleet": "SolarEdge case", "kind": "case modules (unlabelled)", "units": cs["n_modules"], "unit_years": uy, "outage_openings": t["n_outage_open"], "outage_per_uy": t["n_outage_open"] / uy,
                 "persistent_openings": t["n_persistent_open"], "persistent_per_uy": t["n_persistent_open"] / uy, "both_per_uy": (t["n_outage_open"] + t["n_persistent_open"]) / uy,
                 "slow_report_lines": t["n_slow_report_lines"], "slow_lines_per_uy": t["n_slow_report_lines"] / uy, "events": t["n_events"], "folded_openings": t["n_folded_outage"] + t["n_folded_persistent"],
                 "data_alarms": t["n_data_alarms"]})  # fmt: skip
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fl, d = dev_run()
    t1 = l1()
    t3, t3c = l3(fl)
    t4, t8 = l4_l8(fl)
    t7, t9 = l7_l9(fl, latest("round4_withheld"))
    for name, t in (
        ("L1_withheld_1d_vs_3d", t1),
        ("L3_label_free_matching", t3),
        ("L3_match_counts", t3c),
        ("L4_misses", t4),
        ("L8_open_vs_stop_end", t8),
        ("L7_folding", t7),
        ("L9_workload", t9),
        ("L2_false_causes", l2()),
        ("L5_eswa_pv_credit", l5()),
        ("L6_pv_false_alarm_rates", l6()),
    ):
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}\n", t.round(3).to_string(index=False, max_colwidth=60))
    pd.DataFrame(prov).drop_duplicates().to_csv(OUT / "L_provenance.csv", index=False)


if __name__ == "__main__":
    main()
