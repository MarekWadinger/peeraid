# type: ignore
# ruff: noqa: E501, E731
"""Tables of H5, H6, H7 of ``review13_prestatement.md`` into ``results/review13/*.csv`` from the latest clean run of ``review13``.
Bootstrap as ``review11_summarise`` (``review_summarise.compare`` / ``boot``, 2000 draws). Run: ``uv run python experiments/review13_summarise.py``."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review13" + SUF)
WIND = ("hot", "penmanshiel", "kelmarsh")
M = "matched:rule_xy"
D = ("rule_xy", "published")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
b3 = lambda n: "0-1" if n <= 1 else ("2" if n == 2 else ">=3")  # noqa: E731
b4 = lambda n: "0" if n == 0 else ("1" if n == 1 else ("2" if n == 2 else ">=3"))  # noqa: E731


def main() -> None:
    res = rs.latest("review13" + SUF)
    fl = {(f["fleet"], f["variant"]): f for f in res["fleets"]}
    prov = {"run": res["_run"], "commit": res["_commit"]}
    h5(fl, prov)
    h6(fl, prov)
    h7(fl, prov)


def get(fl, v):
    return {f: fl[(f, v)] for f in WIND}


def h5(fl, prov) -> None:
    out = []
    for v in ("ref", "a", "b"):
        f = get(fl, v)
        A, T = ("ours_1d", M), ("ours_3d", M)
        ra = {r["scope"]: r for r in rs.compare(f, A, T, {}, bins=("all",)) if r["bin"] == "all"}
        rd = {r["scope"]: r for r in rs.compare(f, A, D, {}, bins=("all",)) if r["bin"] == "all"}
        for scope in (*WIND, "pooled"):
            used = WIND if scope == "pooled" else (scope,)
            nd = np.concatenate([f[g]["n_def"] for g in used])
            sh = {k: float(np.mean([b3(n) == k for n in nd])) for k in ("0-1", "2", ">=3")}
            out.append({"variant": v, "scope": scope, "n_stops": len(nd), "recall_1d": ra[scope]["recall_a"], "recall_3d": ra[scope]["recall_b"],
                        "d_1d_3d": ra[scope]["diff_a_minus_b"], "d_1d_3d_lo": ra[scope]["diff_lo"], "d_1d_3d_hi": ra[scope]["diff_hi"],
                        "recall_duration_rule": rd[scope]["recall_b"], "d_1d_dur": rd[scope]["diff_a_minus_b"], "d_1d_dur_lo": rd[scope]["diff_lo"],
                        "d_1d_dur_hi": rd[scope]["diff_hi"], "P_0_1": sh["0-1"], "P_2": sh["2"], "P_ge3": sh[">=3"],
                        "valid_days_in_stops_mean": float(np.mean(np.concatenate([f[g]["n_valid_days_in_stops"] for g in used]))),
                        "cut_1d": ";".join(f"{g}={rs.row_of(f[g], *A)['knob']:.4f}" for g in used),
                        "cut_3d": ";".join(f"{g}={rs.row_of(f[g], *T)['knob']:.4f}" for g in used),
                        "all_matches_ok": all(rs.row_of(f[g], *k).get("ok") is not False for g in used for k in (A, T))})  # fmt: skip
    pd.DataFrame(out).assign(**prov).to_csv(OUT / "H5_gate_variants.csv", index=False)


def binrows(f, a, b, binfn, order, nd_key, label, scope_used):
    """Recall of a and b and a - b by deficit-day bin over ``scope_used`` farms (pooled)."""
    items = [rs._item(f[g], rs.row_of(f[g], *a), rs.row_of(f[g], *b)) for g in scope_used]
    rows = []
    for k in order:
        its = [
            {**it, "_m": np.array([binfn(n) == k for n in f[g][nd_key]])}
            for g, it in zip(scope_used, items, strict=True)
        ]
        r = rs.boot(its, "all", mask_fn=lambda it: it["_m"])
        rows.append(
            {
                **label,
                "bin": k,
                "n": r["n"],
                "recall_a": r["recall_a"],
                "recall_b": r["recall_b"],
                "diff_a_minus_b": r["diff"],
                "diff_lo": r["lo"],
                "diff_hi": r["hi"],
            }
        )
    return rows


def h6(fl, prov) -> None:
    f = get(fl, "ref")
    out, bins = [], []
    for mode, lab in ((M, "duration rule exempt count"), ("open:2.0", "2.0 openings per turbine-year")):
        for nm, a, b in (("1d-2d", "ours_1d", "ours_2d"), ("2d-3d", "ours_2d", "ours_3d")):
            for r in rs.compare(f, (a, mode), (b, mode), {"target": lab, "pair": nm}, bins=("all",)):
                if r["bin"] == "NOT_OK":
                    out.append(r)
                    continue
                if r["scope"] in f:
                    ra, rb = rs.row_of(f[r["scope"]], a, mode), rs.row_of(f[r["scope"]], b, mode)
                    r |= {"cut_a": ra["knob"], "cut_b": rb["knob"]}
                out.append(r)
    for nm, a, b in (("1d-2d", "ours_1d", "ours_2d"), ("2d-3d", "ours_2d", "ours_3d")):
        for scope in (*WIND, "pooled"):
            used = WIND if scope == "pooled" else (scope,)
            bins += binrows(
                f,
                (a, M),
                (b, M),
                b3,
                ("0-1", "2", ">=3"),
                "n_def",
                {"target": "duration rule exempt count", "pair": nm, "scope": scope},
                used,
            )
    pd.DataFrame(out).assign(**prov).to_csv(OUT / "H6_two_day.csv", index=False)
    pd.DataFrame(bins).assign(**prov).to_csv(OUT / "H6_two_day_bins.csv", index=False)


def counts(f, used, binfn, key, order):
    A, T = ("ours_1d", M), ("ours_3d", M)
    n, d1, d3 = {k: 0 for k in order}, {k: 0 for k in order}, {k: 0 for k in order}
    for g in used:
        e1, e3 = rs.row_of(f[g], *A)["episodes"]["det"], rs.row_of(f[g], *T)["episodes"]["det"]
        for nd, x, y in zip(f[g][key], e1, e3, strict=True):
            k = binfn(nd)
            n[k] += 1
            d1[k] += int(x)
            d3[k] += int(y)
    return n, d1, d3


def h7(fl, prov) -> None:
    f = get(fl, "ref")
    A, T = ("ours_1d", M), ("ours_3d", M)
    meas = {r["scope"]: r for r in rs.compare(f, A, T, {}, bins=("all",)) if r["bin"] == "all"}
    o4, o3 = ("0", "1", "2", ">=3"), ("0-1", "2", ">=3")
    rows, preds = [], []
    for scope in (*WIND, "pooled"):
        used = WIND if scope == "pooled" else (scope,)
        n, d1, d3 = counts(f, used, b4, "n_def9", o4)
        for k in o4:
            rows.append({"definition": "label-free (d <= -0.9)", "scope": scope, "bin": k, "n": n[k], "P_b": n[k] / sum(n.values()),
                         "recall_1d": d1[k] / n[k] if n[k] else np.nan, "recall_3d": d3[k] / n[k] if n[k] else np.nan})  # fmt: skip
        nl, e1, e3 = counts(f, used, b4, "n_def", o4)
        for k in ("0", "1"):
            rows.append({"definition": "label-matched (c3), bins 0 and 1 apart", "scope": scope, "bin": k, "n": nl[k], "P_b": nl[k] / sum(nl.values()),
                         "recall_1d": e1[k] / nl[k] if nl[k] else np.nan, "recall_3d": e3[k] / nl[k] if nl[k] else np.nan})  # fmt: skip
    for tgt in WIND:
        oth = [g for g in WIND if g != tgt]
        for binfn, order, tag in ((b4, o4, "4 bins (0,1,2,>=3)"), (b3, o3, "3 bins (0-1,2,>=3)")):
            n_o, d1_o, d3_o = counts(f, oth, binfn, "n_def9", order)
            n_t, _, _ = counts(f, (tgt,), binfn, "n_def9", order)
            tot = sum(n_t.values())
            pred, empty = 0.0, []
            for k in order:
                if n_o[k] == 0:
                    empty.append(k)
                    continue
                pred += n_t[k] / tot * (d1_o[k] - d3_o[k]) / n_o[k]
            preds.append({"target": tgt, "bins": tag, "predicted_gap": pred, "measured_gap": meas[tgt]["diff_a_minus_b"], "lo": meas[tgt]["diff_lo"], "hi": meas[tgt]["diff_hi"],
                          "abs_error": abs(pred - meas[tgt]["diff_a_minus_b"]), "within_0.05": abs(pred - meas[tgt]["diff_a_minus_b"]) <= 0.05, "empty_bins_in_others": ",".join(empty)})  # fmt: skip
    miss = []
    for nm in ("ours_1d", "ours_3d"):
        tot_m = tot_open = 0
        for g in WIND:
            p = rs.row_of(f[g], nm, M)["params"]
            miss.append(
                {
                    "alarm": nm,
                    "scope": g,
                    "n_missed": p["n_missed"],
                    "n_missed_start_open": p["n_missed_start_open"],
                    "n_stops": rs.row_of(f[g], nm, M)["metrics"]["n_episodes"],
                }
            )
            tot_m += p["n_missed"]
            tot_open += p["n_missed_start_open"]
        miss.append(
            {
                "alarm": nm,
                "scope": "pooled",
                "n_missed": tot_m,
                "n_missed_start_open": tot_open,
                "n_stops": sum(m["n_stops"] for m in miss if m["alarm"] == nm and m["scope"] in WIND),
            }
        )
    pd.DataFrame(rows).assign(**prov).to_csv(OUT / "H7_bins.csv", index=False)
    pd.DataFrame(preds).assign(**prov).to_csv(OUT / "H7_prediction.csv", index=False)
    pd.DataFrame(miss).assign(**prov).to_csv(OUT / "H7_misses_start_open.csv", index=False)


if __name__ == "__main__":
    main()
