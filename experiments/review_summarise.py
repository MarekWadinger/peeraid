# type: ignore
# ruff: noqa: E501
"""Tables of the review analyses A-K (``review_analyses_prestatement.md``) into ``results/review/*.csv``.

Reads the latest clean runs of ``review_wind``, ``review_wind_k``, ``review_pv_{9069,7333}``, ``review_care_{a,b,c}`` and,
for A and E, the stored ``types_wind_split``, ``v6_wind_*`` and ``withheld_hot2025`` runs (the sealed data are never
loaded). Intervals: unit x month paired two-way block bootstrap (``anomalydetection.blockboot``, 2000 draws, seeds 0 / 1 as
``v6_summarise``). Run: ``uv run python experiments/review_summarise.py``. EXPLORATORY.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from anomalydetection.blockboot import percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review"
WIND = ("hot", "penmanshiel", "kelmarsh")
N_BOOT = 2000
BINS = {"all": (1, 10**9), "1": (1, 1), "2": (2, 2), "3-6": (3, 6), ">=7": (7, 10**9)}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v6s = _load("v6_summarise")
latest = v6s.latest


def row_of(fl: dict, method: str, mode: str) -> dict:
    return next(r for r in fl["rows"] if r["method"] == method and r["mode"] == mode)


# --- bootstrap on episode tables -------------------------------------------------------------------------------------


def _binmask(dur, lo: int, hi: int) -> np.ndarray:
    d = np.asarray(dur)
    return (d >= lo) & (d <= hi)


def boot(items: list[dict], binname: str = "all", mask_fn=None) -> dict:
    """Recall of column 0 (and, if present, column 1) over the episodes of the fleets in ``items`` in one stop-length bin,
    with the paired difference (0 minus 1) and its 95 % interval. Each item: det (n x k), dur (n), u, m, nu, nm."""
    num, den, unit, month, u_str, m_str = [], [], [], [], [], []
    u_off = m_off = 0
    lo_, hi_ = BINS[binname]
    for i, it in enumerate(items):
        det = np.asarray(it["det"], dtype=float)
        mk = _binmask(it["dur"], lo_, hi_)
        if mask_fn is not None:
            mk &= mask_fn(it)
        num.append(det * mk[:, None])
        den.append(mk.astype(float))
        unit.append(np.asarray(it["u"], dtype=int) + u_off)
        month.append(np.asarray(it["m"], dtype=int) + m_off)
        u_str += [i] * it["nu"]
        m_str += [i] * it["nm"]
        u_off += it["nu"]
        m_off += it["nm"]
    num, den, unit, month = np.vstack(num), np.concatenate(den), np.concatenate(unit), np.concatenate(month)
    n = int(den.sum())
    k = num.shape[1]
    nan = {
        "n": n,
        "recall_a": np.nan,
        "recall_b": np.nan,
        "diff": np.nan,
        "lo": np.nan,
        "hi": np.nan,
        "lo_a": np.nan,
        "hi_a": np.nan,
    }
    if n == 0:
        return nan
    uc = stratified_counts(np.array(u_str), N_BOOT, seed=0)
    mc = stratified_counts(np.array(m_str), N_BOOT, seed=1)
    d = two_way_ratio(num, den, unit, month, uc, mc)
    ra = float(num[:, 0].sum() / den.sum())
    out = {"n": n, "recall_a": ra, "recall_b": np.nan, "diff": np.nan, "lo": np.nan, "hi": np.nan}
    out["lo_a"], out["hi_a"] = (np.nan, np.nan) if np.isnan(d[:, 0]).all() else percentile_interval(d[:, 0])
    if k > 1:
        rb = float(num[:, 1].sum() / den.sum())
        diff = d[:, 0] - d[:, 1]
        out |= {"recall_b": rb, "diff": ra - rb}
        if not np.isnan(diff).all():
            out["lo"], out["hi"] = percentile_interval(diff)
    return out


def _item(fl: dict, a: dict, b: dict | None, units_key="units", months_key="months") -> dict:
    ea = a["episodes"]
    det = [ea["det"]] if b is None else [ea["det"], b["episodes"]["det"]]
    if b is not None:
        eb = b["episodes"]
        assert ea["u"] == eb["u"] and ea["m"] == eb["m"] and ea["dur"] == eb["dur"], "episode tables not paired"
    return {
        "det": np.column_stack(det),
        "dur": ea["dur"],
        "u": ea["u"],
        "m": ea["m"],
        "nu": len(fl[units_key]),
        "nm": len(fl[months_key]),
    }


def compare(
    fleets: dict[str, dict], a: tuple, b: tuple | None, label: dict, bins=tuple(BINS), fleet_rows=None
) -> list[dict]:
    """Rows for scopes (each fleet, pooled) and bins: a = (method, mode), b = (method, mode) or None. ``fleet_rows``: fn(fleet,
    method, mode) -> row (default: the run's own rows). A fleet whose ``a`` or ``b`` row has ok False is flagged and left out
    of the pooled scope."""
    get = fleet_rows or (lambda f, m, mo: row_of(fleets[f], m, mo))
    rows = []
    used = []
    info = {}
    for f in fleets:
        ra = get(f, *a)
        rb = get(f, *b) if b else None
        ok = (ra.get("ok") is not False) and (rb is None or rb.get("ok") is not False)
        info[f] = (ra, rb, ok)
        if ok:
            used.append(f)
    for scope in (*fleets, "pooled"):
        fl = used if scope == "pooled" else ([scope] if info[scope][2] else [])
        if not fl:
            continue
        items = [_item(fleets[f], info[f][0], info[f][1]) for f in fl]
        fa = sum(info[f][0]["metrics"]["n_false_exempt"] for f in fl)
        fb = sum(info[f][1]["metrics"]["n_false_exempt"] for f in fl) if b else np.nan
        uy = sum(info[f][0]["metrics"]["unit_years"] for f in fl)
        for bn in bins:
            r = boot(items, bn)
            rows.append({**label, "scope": scope, "bin": bn, "fleets_used": ",".join(fl), "n_faults": r["n"], "recall_a": r["recall_a"],
                         "recall_a_lo": r["lo_a"], "recall_a_hi": r["hi_a"], "recall_b": r["recall_b"], "diff_a_minus_b": r["diff"],
                         "diff_lo": r["lo"], "diff_hi": r["hi"], "false_exempt_a": fa, "false_exempt_b": fb,
                         "false_per_unit_year_a": fa / uy})  # fmt: skip
    for f in fleets:
        if not info[f][2]:
            rows.append({**label, "scope": f, "bin": "NOT_OK", "fleets_used": "", "false_exempt_a": info[f][0]["metrics"]["n_false_exempt"],
                         "false_exempt_b": info[f][1]["metrics"]["n_false_exempt"] if b else np.nan})  # fmt: skip
    return rows


# --- A: stored runs --------------------------------------------------------------------------------------------------


def analysis_a() -> pd.DataFrame:
    tw = latest("types_wind_split")
    runs = {f: latest(f"v6_wind_{f}") for f in WIND}
    fleets = {f["fleet"]: f for f in tw["fleets"]}
    rows = []
    for comp in ("rule_xy", "peers_leloux", "v2021"):
        for setting in ("published", "matched"):

            def get(f, m, mo, setting=setting, comp=comp):
                if m == "ours":
                    return (
                        fleets[f]["outage"]
                        if setting == "published"
                        else next(r for r in fleets[f]["matched"] if r["mode"] == f"matched:{comp}")
                    )
                return row_of(runs[f], comp, "published")

            rows += compare(
                fleets,
                ("ours", ""),
                (comp, ""),
                {"setting": setting, "vs": comp, "source": f"{tw['_run']} + v6_wind_*"},
                fleet_rows=get,
            )
    return pd.DataFrame(rows)


# --- B, C, D, K from review_wind -----------------------------------------------------------------------------------------


def wind_run(name: str = "review_wind") -> dict[str, dict]:
    res = latest(name)
    return {f["fleet"]: f for f in res["fleets"]} | {"_run": res["_run"], "_commit": res["_commit"]}


def pairs_table(fleets: dict, pairs: list[tuple], tag: str) -> pd.DataFrame:
    fl = {k: v for k, v in fleets.items() if not k.startswith("_")}
    rows = []
    for lab, a, b in pairs:
        rows += compare(
            fl, a, b, {"pair": lab, "a": f"{a[0]}|{a[1]}", "b": f"{b[0]}|{b[1]}" if b else "", "analysis": tag}
        )
    return pd.DataFrame(rows)


def analysis_b(w: dict) -> pd.DataFrame:
    P = []
    for ours, comp, lab in (
        ("ours_1d", "rule_xy_1d", "B1 ours_1d vs rule_xy with major rule at 1 day"),
        ("ours_1d", "rule_xy_major1d", "B1 ours_1d vs rule_xy major rule only, 1 day"),
        ("ours_1d", "leloux_pub", "B1 ours_1d vs Leloux n=1 (leloux_pub)"),
        ("ours_3d", "rule_xy", "B2 ours_3d vs rule_xy published (3-day major)"),
        ("ours_3d", "peers_leloux", "B2 ours_3d vs Leloux published (n=3)"),
        ("ours_3d", "v2021", "B2 ours_3d vs v2021"),
        ("ours_3d", "rule_xy_1d", "B2b ours_3d vs rule_xy 1-day"),
        ("ours_3d", "leloux_pub", "B2b ours_3d vs Leloux n=1"),
        ("ours_1d", "rule_xy", "ref ours_1d vs rule_xy published (as split_baselines)"),
        ("ours_1d", "peers_leloux", "ref ours_1d vs Leloux published"),
        ("ours_1d", "v2021", "ref ours_1d vs v2021"),
    ):
        P.append((lab, (ours, f"matched:{comp}"), (comp, "published")))
    for comp in ("rule_xy", "peers_leloux", "v2021", "rule_xy_1d", "leloux_pub"):
        P.append(
            (
                f"B cost: ours_3d minus ours_1d at the target of {comp}",
                ("ours_3d", f"matched:{comp}"),
                ("ours_1d", f"matched:{comp}"),
            )
        )
    return pairs_table(w, P, "B")


def analysis_c(w: dict) -> pd.DataFrame:
    P = []
    for comp in ("rule_xy", "peers_leloux"):
        P += [
            (f"C combined, outage cut moved, vs {comp}", ("combined_outcut", f"matched:{comp}"), (comp, "published")),
            (f"C combined, coupled (v6), vs {comp}", ("combined_coupled", f"matched:{comp}"), (comp, "published")),
            (
                f"C combined outage cut moved minus option A outage alarm (same target {comp})",
                ("combined_outcut", f"matched:{comp}"),
                ("ours_1d", f"matched:{comp}"),
            ),
            (
                f"C combined coupled minus combined outage cut moved ({comp})",
                ("combined_coupled", f"matched:{comp}"),
                ("combined_outcut", f"matched:{comp}"),
            ),
            (f"C option A outage alarm vs {comp}", ("ours_1d", f"matched:{comp}"), (comp, "published")),
        ]
    t = pairs_table(w, P, "C")
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    m = []
    for comp in ("rule_xy", "peers_leloux"):
        for meth in ("combined_outcut", "combined_coupled", "ours_1d"):
            for scope in (*fl, "pooled"):
                fs = list(fl) if scope == "pooled" else [scope]
                rs = [row_of(fl[f], meth, f"matched:{comp}") for f in fs]
                ok = all(r["ok"] for r in rs)
                n_f = sum(len(fl[f]["episodes"]) for f in fs)
                n_open = sum(r["params"]["n_start_open"] for r in rs)
                n_miss = sum(r["params"]["n_missed"] for r in rs)
                n_miss_open = sum(r["params"]["n_missed_start_open"] for r in rs)
                n_det = sum(r["metrics"]["n_detected"] for r in rs)
                m.append({"analysis": "C masking", "vs": comp, "method": meth, "scope": scope, "match_ok_all_fleets": ok, "n_faults": n_f, "recall": n_det / n_f,
                          "n_start_under_open_alarm": n_open, "share_start_under_open": n_open / n_f, "n_missed": n_miss,
                          "n_missed_start_under_open": n_miss_open, "cut": ",".join(f"{r['knob']:.4f}" for r in rs),
                          "target_false": sum(r["params"]["target_false_exempt"] for r in rs),
                          "realised_false": sum(r["params"]["realised_false_exempt"] for r in rs)})  # fmt: skip
    for meth in ("combined_v6", "ours_1d"):  # published settings (no matching)
        for scope in (*fl, "pooled"):
            fs = list(fl) if scope == "pooled" else [scope]
            rs = [row_of(fl[f], meth, "published") for f in fs]
            n_f = sum(len(fl[f]["episodes"]) for f in fs)
            n_open = sum(r["params"]["n_start_open"] for r in rs)
            m.append({"analysis": "C masking", "vs": "published settings", "method": meth, "scope": scope, "n_faults": n_f,
                      "recall": sum(r["metrics"]["n_detected"] for r in rs) / n_f, "n_start_under_open_alarm": n_open,
                      "share_start_under_open": n_open / n_f, "n_missed": sum(r["params"]["n_missed"] for r in rs),
                      "n_missed_start_under_open": sum(r["params"]["n_missed_start_open"] for r in rs),
                      "realised_false": sum(r["metrics"]["n_false_exempt"] for r in rs)})  # fmt: skip
    return t, pd.DataFrame(m)


def analysis_c_scan() -> pd.DataFrame:
    """Combined rule scanned over d_big (d_small 0.05): counts, recall and masking (added after the first run)."""
    w = wind_run("review_combined_scan")
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    grid = sorted({r["knob"] for f in fl.values() for r in f["rows"]})
    rows = []
    for d in grid:
        rs = {f: next(r for r in fl[f]["rows"] if r["knob"] == d) for f in fl}
        n_f = sum(len(fl[f]["episodes"]) if "episodes" in fl[f] else rs[f]["metrics"]["n_episodes"] for f in fl)
        row = {"d_big": d, "pooled_false_exempt": sum(r["metrics"]["n_false_exempt"] for r in rs.values()),
               "pooled_recall": sum(r["metrics"]["n_detected"] for r in rs.values()) / n_f,
               "pooled_share_start_under_open": sum(r["params"]["n_start_open"] for r in rs.values()) / n_f, "source": w["_run"]}  # fmt: skip
        for f in fl:
            row[f"{f}_false_exempt"] = rs[f]["metrics"]["n_false_exempt"]
            row[f"{f}_recall"] = rs[f]["metrics"]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def analysis_d(w: dict) -> pd.DataFrame:
    P = []
    for comp in ("rule_xy", "rule_xy_1d", "peers_leloux", "leloux_pub", "v2021"):
        P += [
            (
                f"D ours_1d minus trivial at the target of {comp}",
                ("ours_1d", f"matched:{comp}"),
                ("trivial", f"matched:{comp}"),
            ),
            (f"D trivial vs {comp}", ("trivial", f"matched:{comp}"), (comp, "published")),
        ]
    P.append(
        (
            "D published cuts: ours_1d 0.5 minus trivial 0.5 (different false-alarm counts)",
            ("ours_1d", "published"),
            ("trivial", "published"),
        )
    )
    return pairs_table(w, P, "D")


def analysis_k() -> pd.DataFrame:
    w = wind_run("review_wind_k")
    P = [
        (f"K ours_1d matched vs {m}", ("ours_1d", f"matched:{m}"), (m, "published"))
        for m in ("papatheou_evs", "cambron_ewma", "skomedal_pub")
    ]
    return pairs_table(w, P, "K")


def analysis_k_published() -> pd.DataFrame:
    """The prediction rule (``papatheou_evs``) at its published setting, per farm and pooled, in the columns of
    ``split_baselines/wind.csv``: exempt false alarms per turbine-year, recall, precision, detection delay in valid days
    (median and 90th percentile over detected stops)."""
    w = wind_run("review_wind_k")
    out, dd_all, tot = [], [], dict.fromkeys(("uy", "fe", "det", "ep", "open", "false"), 0.0)
    for f, x in w.items():
        if f.startswith("_"):
            continue
        r = next(r for r in x["rows"] if r["method"] == "papatheou_evs" and r["mode"] == "published")
        m, ttd = r["metrics"], np.asarray(r["episodes"]["ttd"], dtype=float)
        dd = ttd[ttd >= 0]
        dd_all.append(dd)
        uy = float(x["unit_years"])
        for k, v in (("uy", uy), ("fe", m["n_false_exempt"]), ("det", m["n_detected"]), ("ep", len(ttd)),
                     ("open", m["n_open"]), ("false", m["n_false"])):  # fmt: skip
            tot[k] += float(v)
        out.append({"scope": f, "method": "papatheou_evs", "fa_per_unit_year": m["false_rate_exempt"], "recall": m["recall"],
                    "precision": m["precision"], "delay_median": float(np.median(dd)), "delay_p90": float(np.percentile(dd, 90)),
                    "n_false_exempt": m["n_false_exempt"], "unit_years": uy, "run": w["_run"]})  # fmt: skip
    dd = np.concatenate(dd_all)
    out.append({"scope": "pooled", "method": "papatheou_evs", "fa_per_unit_year": tot["fe"] / tot["uy"],
                "recall": tot["det"] / tot["ep"], "precision": (tot["open"] - tot["false"]) / tot["open"],
                "delay_median": float(np.median(dd)), "delay_p90": float(np.percentile(dd, 90)),
                "n_false_exempt": tot["fe"], "unit_years": tot["uy"], "run": w["_run"]})  # fmt: skip
    return pd.DataFrame(out)


# --- E, G, H, I --------------------------------------------------------------------------------------------------------------


def _workload(name: str, m_out: dict, m_per: dict | None, n_ep: int, n_mon_days: int) -> dict:
    uy = m_out["unit_years"]
    d = {"fleet": name, "unit_years": uy, "n_labelled_episodes": n_ep, "labelled_episodes_per_turbine_year": n_ep / uy,
         "outage_openings": m_out["n_open"], "outage_openings_per_turbine_year": m_out["n_open"] / uy,
         "outage_false_raw": m_out["n_false"], "outage_false_raw_per_turbine_year": m_out["n_false"] / uy,
         "outage_false_exempt": m_out["n_false_exempt"], "outage_false_exempt_per_turbine_year": m_out["n_false_exempt"] / uy,
         "outage_precision": m_out["precision"], "share_raw_false_removed_by_exemption": 1 - m_out["n_false_exempt"] / m_out["n_false"],
         "farm_weeks": n_mon_days / 7.0, "outage_openings_per_farm_week": m_out["n_open"] / (n_mon_days / 7.0),
         "outage_recall": m_out["recall"], "outage_detected": m_out["n_detected"]}  # fmt: skip
    if m_per is not None:
        d |= {"persistent_openings": m_per["n_open"], "persistent_openings_per_turbine_year": m_per["n_open"] / uy,
              "persistent_false_raw_per_turbine_year": m_per["n_false"] / uy, "persistent_false_exempt_per_turbine_year": m_per["n_false_exempt"] / uy,
              "persistent_precision": m_per["precision"],
              "both_types_openings_per_turbine_year": (m_out["n_open"] + m_per["n_open"]) / uy}  # fmt: skip
    return d


def analysis_e(w: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    tw = latest("types_wind_split")
    stored = {f["fleet"]: f for f in tw["fleets"]}
    rows = []
    for f, x in fl.items():
        o, p = row_of(x, "ours_1d", "published"), row_of(x, "ours_persistent", "published")
        assert o["metrics"]["n_false_exempt"] == stored[f]["outage"]["metrics"]["n_false_exempt"], (
            "dev outage row differs from the stored run"
        )
        r = _workload(f, o["metrics"], p["metrics"], x["n_episodes"], x["n_mon_days"])
        r |= {"folded_outage_openings_not_removed_in_scoring": stored[f]["n_folded_outage"], "folded_outage_in_labelled_fault": stored[f]["n_folded_outage_in_fault"],
              "source": f"{w['_run']}; fleet-wide counts {tw['_run']}"}  # fmt: skip
        rows.append(r)
    tot = {
        k: sum(r[k] for r in rows)
        for k in (
            "unit_years",
            "n_labelled_episodes",
            "outage_openings",
            "outage_false_raw",
            "outage_false_exempt",
            "farm_weeks",
        )
    }
    n_o = sum(row_of(x, "ours_1d", "published")["metrics"]["n_open"] for x in fl.values())
    rows.append({"fleet": "pooled", **tot, "outage_precision": 1 - tot["outage_false_raw"] / n_o, "labelled_episodes_per_turbine_year": tot["n_labelled_episodes"] / tot["unit_years"],
                 "outage_openings_per_turbine_year": tot["outage_openings"] / tot["unit_years"],
                 "outage_false_raw_per_turbine_year": tot["outage_false_raw"] / tot["unit_years"],
                 "outage_false_exempt_per_turbine_year": tot["outage_false_exempt"] / tot["unit_years"],
                 "share_raw_false_removed_by_exemption": 1 - tot["outage_false_exempt"] / tot["outage_false_raw"]})  # fmt: skip
    # withheld year, stored run
    sres, srun, scommit = (lambda r: (r[0], r[1], r[2]))(_withheld())
    n_days = None
    ws = _workload(
        "hot2025_withheld", sres["outage"]["metrics"], sres["persistent"]["metrics"], sres["n_episodes"], np.nan
    )
    d0, d1 = pd.Timestamp(sres["hist_end"]), pd.Timestamp(sres["last_day"])
    n_days = int((d1 - d0).days) + 1
    ws["farm_weeks"] = n_days / 7.0
    ws["outage_openings_per_farm_week"] = sres["outage"]["metrics"]["n_open"] / ws["farm_weeks"]
    ws["source"] = f"{srun} (commit {scommit[:7]})"
    rows.append(ws)
    # P2 without the faults that start 2025-10-03
    eps = pd.DataFrame(sres["scored_episodes"])
    a = sres["outage"]["episodes"]
    assert len(eps) == len(a["u"]) == len(a["det"]), "stored per-episode tables are not aligned"
    assert all(
        res_u == eps_u for res_u, eps_u in zip([sres["units"][int(i)] for i in a["u"]], eps["unit"], strict=True)
    ), "unit order differs"
    drop = (eps["onset"] == "2025-10-03").to_numpy()
    comp = {r["method"]: r for r in sres["competitors"]}
    matched = {r["mode"].split(":", 1)[1]: r for r in sres["matched"]}
    sm = _load("withheld_hot2025_summarise")
    nu, nm = sres["n_units"], len(sres["months"])

    def subset(row, keep):
        ep = row["episodes"]
        return {
            "episodes": {
                k: [v for v, k_ in zip(ep[k], keep, strict=True) if k_] for k in ("u", "m", "det", "ttd", "dur")
            }
        }

    p = []
    for scope, keep in (("all", np.ones(len(eps), bool)), ("without_2025-10-03_faults", ~drop)):
        for name in ("rule_xy", "peers_leloux", "v2021"):
            r = sm.boot(subset(matched[name], keep), subset(comp[name], keep), nu, nm)
            p.append({"scope": scope, "competitor": name, "n_faults": r["n"], "n_removed": int((~keep).sum()), "matched_ok": matched[name]["ok"],
                      "recall_ours_matched": r["recall_ours"], "recall_competitor": r["recall_comp"], "diff": r["diff"], "ci_lo": r["lo"],
                      "ci_hi": r["hi"], "p2_rule_pass": bool(name == "rule_xy" and matched[name]["ok"] and r["diff"] > 0 and r["lo"] > 0) if name == "rule_xy" else np.nan,
                      "source": srun})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(p)


def _withheld():
    sm = _load("withheld_hot2025_summarise")
    return sm.latest_clean("withheld_hot2025")


def analysis_g(w: dict) -> pd.DataFrame:
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    rows = []
    for scope in (*fl, "pooled"):
        eps = pd.concat(
            [pd.DataFrame(fl[f]["episodes"]).assign(fleet=f) for f in (fl if scope == "pooled" else [scope])]
        )
        long = eps[eps["days"] >= 30]
        share = long["days_under_alarm"] / long["fault_days_in_data"]
        rows.append({"analysis": "G1 stops >= 30 days", "scope": scope, "n_stops": len(long), "median_share_days_under_alarm": float(share.median()) if len(long) else np.nan,
                     "mean_share": float(share.mean()) if len(long) else np.nan,
                     "pooled_day_share": float(long["days_under_alarm"].sum() / long["fault_days_in_data"].sum()) if len(long) else np.nan,
                     "n_stops_share_below_half": int((share < 0.5).sum()), "n_stops_never_alarmed": int((long["days_under_alarm"] == 0).sum()),
                     "median_alarm_run_days": float(long["alarm_run_days"].median()) if long["alarm_run_days"].notna().any() else np.nan,
                     "n_alarm_run_censored_or_none": int(long["alarm_run_days"].isna().sum()), "median_stop_days": float(long["days"].median()) if len(long) else np.nan})  # fmt: skip
    # G2: recall after a recent fault vs other faults
    ex = []
    for scope in (*fl, "pooled"):
        fs = list(fl) if scope == "pooled" else [scope]
        items_recent = []
        for f in fs:
            o = row_of(fl[f], "ours_1d", "published")
            gap = np.array([(-1 if e["prev_gap"] is None else e["prev_gap"]) for e in fl[f]["episodes"]])
            recent = (gap >= 1) & (gap <= 45)
            items_recent.append((f, recent))
        items = []
        for (f, recent), _f in zip(items_recent, fs, strict=True):
            o = row_of(fl[f], "ours_1d", "published")
            ep = o["episodes"]
            it = {
                "det": np.column_stack([ep["det"], ep["det"]]),
                "dur": ep["dur"],
                "u": ep["u"],
                "m": ep["m"],
                "nu": len(fl[f]["units"]),
                "nm": len(fl[f]["months"]),
                "recent": recent,
            }
            items.append(it)
        # recall(recent) - recall(other): bootstrap with masks
        num, den_r, den_o, unit, month, us, ms = [], [], [], [], [], [], []
        uo = mo = 0
        for i, it in enumerate(items):
            det = np.asarray(it["det"][:, 0], dtype=float)
            num.append(det)
            den_r.append(it["recent"].astype(float))
            den_o.append((~it["recent"]).astype(float))
            unit.append(np.asarray(it["u"], dtype=int) + uo)
            month.append(np.asarray(it["m"], dtype=int) + mo)
            us += [i] * it["nu"]
            ms += [i] * it["nm"]
            uo += it["nu"]
            mo += it["nm"]
        num, den_r, den_o, unit, month = (
            np.concatenate(num),
            np.concatenate(den_r),
            np.concatenate(den_o),
            np.concatenate(unit),
            np.concatenate(month),
        )
        uc, mc = stratified_counts(np.array(us), N_BOOT, 0), stratified_counts(np.array(ms), N_BOOT, 1)
        dr = two_way_ratio(num * den_r, den_r, unit, month, uc, mc)[:, 0]
        do = two_way_ratio(num * den_o, den_o, unit, month, uc, mc)[:, 0]
        diff = dr - do
        lo, hi = percentile_interval(diff)
        rr = float((num * den_r).sum() / den_r.sum()) if den_r.sum() else np.nan
        ro = float((num * den_o).sum() / den_o.sum())
        ex.append({"analysis": "G2 recall after a fault ended within 1-45 days", "scope": scope, "n_after_recent_fault": int(den_r.sum()), "recall_after_recent": rr,
                   "n_other": int(den_o.sum()), "recall_other": ro, "diff_recent_minus_other": rr - ro, "lo": lo, "hi": hi,
                   "recent_lo": percentile_interval(dr)[0], "recent_hi": percentile_interval(dr)[1]})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(ex)


def analysis_h(w: dict) -> pd.DataFrame:
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    tw = latest("types_wind_split")
    st = {f["fleet"]: f for f in tw["fleets"]}
    rows = []
    for f in fl:
        for comp in ("peers_leloux", "leloux_pub"):
            r = row_of(fl[f], "ours_1d", f"matched_ext:{comp}")
            d = {"fleet": f, "competitor": comp, "target_false_exempt": r["params"]["target_false_exempt"],
                 "ours_closest_reachable_bracket_0.06_to_3.0": r["params"]["realised_false_exempt"], "cut": r["knob"], "match_ok": r["ok"], "recall_at_that_point": r["metrics"]["recall"], "source": w["_run"]}  # fmt: skip
            if comp == "peers_leloux":
                s = next(x for x in st[f]["matched"] if x["mode"] == "matched:peers_leloux")
                d |= {
                    "stored_bracket_0.06_to_1.5_realised": s["params"]["realised_false_exempt"],
                    "stored_cut": s["knob"],
                    "stored_ok": s["ok"],
                    "stored_source": tw["_run"],
                }
            rows.append(d)
    return pd.DataFrame(rows)


def analysis_i(w: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    grid = sorted({r["knob"] for f in fl.values() for r in f["rows"] if r["mode"] == "curve"})
    leloux = {f: row_of(fl[f], "peers_leloux", "published")["metrics"]["n_false_exempt"] for f in fl}
    target = int(sum(leloux.values()))
    rows = []
    for d in grid:
        rs = {f: next(r for r in fl[f]["rows"] if r["mode"] == "curve" and r["knob"] == d) for f in fl}
        items = [_item(fl[f], rs[f], None) for f in fl]
        b = boot(items)
        uy = sum(r["metrics"]["unit_years"] for r in rs.values())
        nf = sum(r["metrics"]["n_false_exempt"] for r in rs.values())
        row = {"d_big": d, "pooled_false_exempt": nf, "pooled_false_per_turbine_year": nf / uy, "pooled_recall": b["recall_a"], "recall_lo": b["lo_a"], "recall_hi": b["hi_a"],
               "n_faults": b["n"], "within_0.8_1.25_of_leloux_pooled_count": bool(0.8 * target <= nf <= 1.25 * target)}  # fmt: skip
        for f in fl:
            row[f"{f}_false_exempt"] = rs[f]["metrics"]["n_false_exempt"]
            row[f"{f}_false_per_turbine_year"] = rs[f]["metrics"]["false_rate_exempt"]
            row[f"{f}_recall"] = rs[f]["metrics"]["recall"]
        rows.append(row)
    t = pd.DataFrame(rows)
    pick = t.iloc[(t["pooled_false_exempt"] - target).abs().argsort(kind="stable")[:1]].assign(
        leloux_pooled_target_count=target,
        leloux_pooled_rate=target
        / sum(row_of(fl[f], "peers_leloux", "published")["metrics"]["unit_years"] for f in fl),
    )
    return t, pick


# --- F ----------------------------------------------------------------------------------------------------------------------


def analysis_f() -> pd.DataFrame:
    rs = [latest("review_pv_9069"), latest("review_pv_7333")]
    f = pd.concat([pd.DataFrame(r["faults"]) for r in rs])
    mm = pd.concat([pd.DataFrame(r["matched"]) for r in rs])
    typ = {"outage": "outage", "step": "persistent", "ramp": "persistent"}
    rows = []

    def per(g, col):
        return g.groupby(["fleet", "seed"])[col].mean()

    for kind in ("outage", "step", "ramp"):
        for comp in ("rule_xy", "peers_leloux", "ali_peer_index", "v2021"):
            m = mm[(mm["type"] == typ[kind]) & (mm["competitor"] == comp)]
            use = list(m.loc[m["n_open"] == m["target"], "fleet"])
            for rule, col in (
                ("alarm already open counts (existing PV rule)", "detected"),
                ("new opening required (wind rule)", "new_opening"),
            ):
                if not use:
                    rows.append(
                        {
                            "kind": kind,
                            "vs": comp,
                            "credit_rule": rule,
                            "fleets_used": "",
                            "note": "match not reached on any fleet",
                        }
                    )
                    continue
                a = f[(f["method"] == f"matched:{comp}") & (f["kind"] == kind) & f["fleet"].isin(use)]
                b = f[(f["method"] == comp) & (f["kind"] == kind) & f["fleet"].isin(use)]
                pub = f[(f["method"] == "ours") & (f["kind"] == kind) & f["fleet"].isin(use)]
                pa, pb = per(a, col), per(b, col)
                d = (pa - pb).dropna()
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                rows.append({"kind": kind, "vs": comp, "credit_rule": rule, "fleets_used": ",".join(use), "n_faults_per_method": len(a), "n_fleet_seeds": len(d),
                             "recall_ours_matched": pa.mean(), "sd_ours_matched": pa.std(ddof=1), "recall_competitor": pb.mean(), "sd_competitor": pb.std(ddof=1),
                             "diff": d.mean(), "diff_lo": d.mean() - half, "diff_hi": d.mean() + half, "recall_ours_published": per(pub, col).mean(),
                             "share_credited_by_already_open_only_ours_matched": float((a["detected"] & ~a["new_opening"]).mean()),
                             "share_credited_by_already_open_only_competitor": float((b["detected"] & ~b["new_opening"]).mean()),
                             "source": ",".join(r["_run"] for r in rs)})  # fmt: skip
    return pd.DataFrame(rows)


# --- J ----------------------------------------------------------------------------------------------------------------------


def analysis_j() -> tuple[pd.DataFrame, pd.DataFrame]:
    cs = importlib.util.spec_from_file_location("care_summarise", ROOT / "experiments" / "care_summarise.py")
    care_sum = importlib.util.module_from_spec(cs)
    cs.loader.exec_module(care_sum)
    by_farm = {f: latest(f"review_care_{f.lower()}") for f in ("A", "B", "C")}
    rows = []
    for key in ("optA_union", "optA_outage"):
        rows += v6s._care_rows(key, by_farm, care_sum)
    mine = pd.DataFrame(rows)
    stored = pd.read_csv(ROOT / "results" / "v6" / "care.csv")
    stored = stored[~stored["method"].str.contains("farm")]
    st = []
    for f, r in by_farm.items():
        s = pd.Series([e["status"] for e in r["events"]]).value_counts()
        st.append(
            {"farm": f, "n_events": len(r["events"]), **{f"status_{k}": int(v) for k, v in s.items()}, "run": r["_run"]}
        )
    return pd.concat([mine, stored], ignore_index=True), pd.DataFrame(st).fillna(0)


# --- main --------------------------------------------------------------------------------------------------------------------


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    out["A_by_stop_length"] = analysis_a()
    w = wind_run()
    out["provenance"] = pd.DataFrame(
        [{"run": w["_run"], "commit": w["_commit"]}] + [{"run": r, "commit": ""} for r in ()]
    )
    out["checks"] = pd.DataFrame([{"fleet": f, **x["checks"]} for f, x in w.items() if not f.startswith("_")])
    out["B_on_delay"] = analysis_b(w)
    c1, c2 = analysis_c(w)
    out["C_combined_recall"], out["C_masking"] = c1, c2
    out["D_trivial"] = analysis_d(w)
    out["C_combined_scan"] = analysis_c_scan()
    e1, e2 = analysis_e(w)
    out["E_workload"], out["E_withheld_p2"] = e1, e2
    g1, g2 = analysis_g(w)
    out["G_long_stops"], out["G_after_recent_fault"] = g1, g2
    out["H_hot_vs_leloux"] = analysis_h(w)
    i1, i2 = analysis_i(w)
    out["I_operating_curve"], out["I_leloux_pooled_point"] = i1, i2
    try:
        out["K_further_competitors"] = analysis_k()
    except FileNotFoundError as e:
        print("K missing:", e)
    try:
        out["F_pv_credit"] = analysis_f()
    except FileNotFoundError as e:
        print("F missing:", e)
    try:
        j1, j2 = analysis_j()
        out["J_care"], out["J_care_status"] = j1, j2
    except FileNotFoundError as e:
        print("J missing:", e)
    for k, t in out.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"== {k} ({len(t)} rows)")
    (OUT / "runs.json").write_text(json.dumps({"review_wind": w["_run"]}) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["k_published"]:  # only the prediction rule's published point, for Table 3 and Fig. 4
        analysis_k_published().to_csv(OUT / "K_prediction_published.csv", index=False)
    else:
        main()
