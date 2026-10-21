"""Summaries of the jam runs (design selection, held-out G1 / G2 / G6, masking G3) from ``result.json`` only.

``uv run python experiments/jam_summarise.py design``   -> results/jam_summary/design_*.csv, frozen.json
``uv run python experiments/jam_summarise.py heldout``  -> results/jam_summary/heldout_*.csv
``uv run python experiments/jam_summarise.py mask``     -> results/jam_summary/mask_*.csv
Selection rule (pre-registered, ``experiments/jam_preregistration.md``): see ``select_amr`` / ``select_ctl``.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "jam_summary"
BAND = (0.5, 1.2)
MIN_EXPECTED = 5.0
"""A design cell (fleet x epsilon) is informative when epsilon x unit-years >= 5 expected false alarms."""
V_TOL = 0.05
RECALL_TIE = 0.005


def latest(name: str) -> Path:
    runs = sorted((RES / name).glob("*/result.json*"))
    if not runs:
        raise FileNotFoundError(name)
    return runs[-1]


def read_run(name: str) -> dict:
    """Latest run's result (plain or gzipped: results above 500 kB are committed as result.json.gz)."""
    p = latest(name)
    return json.loads(gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text())


def design_frame(name: str) -> pd.DataFrame:
    run = read_run(name)
    rows = []
    for f in run["folds"]:
        for r in f["rows"]:
            rows.append({"fleet": f["fleet"], "fold": f["fold"], "fold_episodes": f["n_episodes"], **r})
    return pd.DataFrame(rows)


def cells(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Pooled per (config, design fleet, epsilon): false rate, total rate, recall."""
    d = df[df["method"] == method]
    g = d.groupby(["key", "fleet", "eps"], as_index=False).agg(
        n_open=("n_open", "sum"), n_false=("n_false_exempt", "sum"), uy=("unit_years", "sum"),
        n_ep=("n_episodes", "sum"), n_det=("n_detected", "sum"),
    )  # fmt: skip
    g["false_rate"] = g["n_false"] / g["uy"]
    g["total_rate"] = g["n_open"] / g["uy"]
    g["informative"] = g["eps"] * g["uy"] >= MIN_EXPECTED
    g["in_band"] = (g["false_rate"] >= BAND[0] * g["eps"]) & (g["false_rate"] <= BAND[1] * g["eps"])
    return g


def fold_recall(df: pd.DataFrame, method: str) -> pd.Series:
    d = df[(df["method"] == method) & (df["n_episodes"] > 0)].copy()
    d["rec"] = d["n_detected"] / d["n_episodes"]
    return d.groupby("key")["rec"].mean()


def select_amr(df: pd.DataFrame, method: str = "amr", keys: set[str] | None = None) -> pd.DataFrame:
    """Rate validity first (share of informative design cells with the false rate in [0.5, 1.2] eps), then mean fold
    recall, then simplicity: candidates = configs within V_TOL of the best validity; best recall; ties (<= 0.005) to
    the smaller complexity."""
    c = cells(df, method)
    c = c[c["informative"]]
    if keys is not None:
        c = c[c["key"].isin(keys)]
    v = c.groupby("key")["in_band"].mean().rename("validity")
    ab = c.assign(ab=np.abs(np.log(c["false_rate"].clip(lower=1e-6) / c["eps"]))).groupby("key")["ab"].median()
    t = pd.concat([v, ab.rename("median_abs_log"), fold_recall(df, method).rename("mean_fold_recall")], axis=1)
    t["n_cells"] = c.groupby("key").size()
    return t.reset_index()


def complexity(key: str) -> int:
    if key.startswith("rq|"):
        return 0
    f, w, fz, xs, n, m = key.split("|")
    return int(fz[2:]) + int(xs[2:]) + int(f != "sb") + (int(n[1:]) - 1) // 2 + (int(m[1:]) > 3)


def pick(t: pd.DataFrame, cx=complexity) -> pd.Series:
    cand = t[t["validity"] >= t["validity"].max() - V_TOL]
    best = cand["mean_fold_recall"].max()
    tie = cand[cand["mean_fold_recall"] >= best - RECALL_TIE].copy()
    tie["cx"] = tie["key"].map(cx)
    return tie.sort_values(["cx", "validity", "mean_fold_recall"], ascending=[True, False, False]).iloc[0]


def select_ctl(df: pd.DataFrame) -> pd.DataFrame:
    """ticket_controller (v3 rule, per design fleet pooled): among cells where the target is reachable (label-free),
    share with false rate <= 1.2 eps and total rate in [0.8, 1.2] eps; then mean fold recall; then simplicity."""
    d = df[df["method"] == "ctl"].copy()
    reach = d.groupby(["fleet", "eps", "key"])["reachable"].all().rename("reach")
    c = cells(df, "ctl").merge(reach.reset_index(), on=["fleet", "eps", "key"])
    c = c[c["informative"] & c["reach"]]
    c["ok"] = (
        (c["false_rate"] <= 1.2 * c["eps"]) & (c["total_rate"] >= 0.8 * c["eps"]) & (c["total_rate"] <= 1.2 * c["eps"])
    )  # noqa: E501
    t = pd.concat([c.groupby("key")["ok"].mean().rename("validity"),
                   fold_recall(df, "ctl").rename("mean_fold_recall")], axis=1)  # fmt: skip
    t["n_cells"] = c.groupby("key").size()
    return t.reset_index()


def ctl_complexity(key: str) -> int:
    sat = key.split("|")[0]
    return {"block": 0, "project": 1, "deep": 2}[sat]


def design() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = design_frame("jam_design")
    frozen: dict[str, str] = {}
    tables = {}
    for fam in ("sb", "fast"):
        keys = {k for k in df.loc[df["method"] == "amr", "key"].unique() if k.startswith(fam + "|")}
        t = select_amr(df, "amr", keys)
        tables[fam] = t
        frozen[f"amr_{fam}"] = str(pick(t)["key"])
        t.to_csv(OUT / f"design_amr_{fam}.csv", index=False)
    both = pd.concat(tables.values(), ignore_index=True)
    frozen["amr_primary"] = str(pick(both)["key"])
    tc = select_ctl(df)
    tc.to_csv(OUT / "design_ctl.csv", index=False)
    frozen["ctl"] = str(pick(tc, ctl_complexity)["key"])
    c = cells(df, "amr")
    for k in ("amr_sb", "amr_fast"):
        c[c["key"] == frozen[k]].to_csv(OUT / f"design_cells_{k}.csv", index=False)
    cells(df, "ctl").query("key == @frozen['ctl']").to_csv(OUT / "design_cells_ctl.csv", index=False)
    try:
        rq = design_frame("jam_design_rq")
        n, m = frozen["amr_primary"].split("|")[-2:]
        keys = {k for k in rq["key"].unique() if k.endswith(f"|{n}|{m}")}
        trq = select_amr(rq, "rq", keys)
        trq.to_csv(OUT / "design_rq.csv", index=False)
        frozen["rq_window"] = str(pick(trq)["key"].split("|")[1][1:])
        cells(rq, "rq").to_csv(OUT / "design_cells_rq.csv", index=False)
    except FileNotFoundError:
        pass
    (OUT / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))
    for name, t in (*tables.items(), ("ctl", tc)):
        print(f"\n{name}: top 8 by (validity, recall)")
        print(t.sort_values(["validity", "mean_fold_recall"], ascending=False).head(8).to_string(index=False))


FLEETS = ("7333", "penmanshiel", "kelmarsh", "9068")
PRIMARY_FLEETS = ("7333", "penmanshiel", "kelmarsh")
STATIC = ("leloux_pub", "leloux_gauss", "skomedal_pub", "skomedal_eps", "cosmo", "cosmo_std", "farouq_730", "farouq_exp",  # noqa: E501
          "safeband_pub", "safeband_eps", "rq_sb", "rq_fast")  # fmt: skip
CONTROLLERS = ("ticket_controller", "aci", "conformal_pid", "shin_cfar", "martinez_gil", "bridges_threshold")
PRIMARY_EPS = 0.5


def heldout_frame() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, tests, meta = [], [], {}
    for fl in FLEETS:
        try:
            run = read_run(f"jam_{fl}")
        except FileNotFoundError:
            continue
        meta[fl] = {k: run[k] for k in ("hist_end", "mon_end", "n_units", "unit_years", "n_episodes", "episodes_by_year",  # noqa: E501
                                        "frozen", "provenance")}  # fmt: skip
        for r in run["rows"]:
            m = r["metrics"]
            uy = m["unit_years"]
            rows.append({"fleet": fl, "method": r["method"], "group": r["group"], "mode": r["mode"], "eps": r["eps"],
                         "knob": r["knob"], "n_open": m["n_open"], "n_false": m["n_false"],
                         "n_false_exempt": m["n_false_exempt"], "unit_years": uy,
                         "false_rate": m["n_false_exempt"] / uy, "false_rate_raw": m["n_false"] / uy,
                         "total_rate": m["n_open"] / uy, "recall": m["recall"], "precision": m["precision"],
                         "f1": m["f1"], "far_day": m["far_day"], "mar": m["mar"], "aad": m["aad"],
                         "ttd_median": m["ttd_median"], "ttd_p90": m["ttd_p90"], "ewr": m["ewr"],
                         "n_episodes": m["n_episodes"], "n_detected": m["n_detected"],
                         "reached": r["info"].get("reached"), "resolvable": r["info"].get("resolvable"),
                         "reachable": r["info"].get("reachable"), "alpha": r["info"].get("alpha")})  # fmt: skip
        for t in run["tests"]:
            tests.append({"fleet": fl, **t})
    df = pd.DataFrame(rows)
    if len(df):
        df["ratio"] = (df["n_false_exempt"] + 0.5) / (df["eps"] * df["unit_years"])
        df["abs_log"] = np.abs(np.log(df["ratio"]))
        df["in_band"] = (df["false_rate"] >= BAND[0] * df["eps"]) & (df["false_rate"] <= BAND[1] * df["eps"])
        df["expected"] = df["eps"] * df["unit_years"]
    return df, pd.DataFrame(tests), meta


def heldout(primary: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df, tests, meta = heldout_frame()
    frozen = json.loads((OUT / "frozen.json").read_text())
    primary = primary or frozen["amr_primary"].split("|")[0]
    pm = f"amr_{primary}"
    df.to_csv(OUT / "heldout_rows.csv", index=False)
    tests.to_csv(OUT / "heldout_tests.csv", index=False)
    nom = df[df["mode"] == "nominal"]
    # G1: cells = held-out fleet x epsilon
    amr = nom[nom["method"] == pm].set_index(["fleet", "eps"])
    amr["unresolvable"] = (amr["resolvable"] == False) | (amr["expected"] < MIN_EXPECTED)  # noqa: E712
    amr.to_csv(OUT / "heldout_g1_amr_cells.csv")
    print(f"primary adaptive model: {pm}")
    for scope, fleets in (("primary fleets (7333, Penmanshiel, Kelmarsh)", PRIMARY_FLEETS), ("all four", FLEETS)):
        sub = amr[amr.index.get_level_values(0).isin(fleets)]
        res = sub[~sub["unresolvable"]]
        print(f"G1 {scope}: cells {len(sub)}, in band {int(sub['in_band'].sum())} ({sub['in_band'].mean():.2f}); "
              f"resolvable cells {len(res)}, in band {int(res['in_band'].sum())} ({res['in_band'].mean():.2f})")  # fmt: skip  # noqa: E501
    keep = nom[nom["fleet"].isin(PRIMARY_FLEETS)]
    ok = keep.merge(amr[["unresolvable"]].reset_index(), on=["fleet", "eps"])
    tab = []
    for scope, d in (("resolvable", ok[~ok["unresolvable"]]), ("all", ok)):
        for meth, g in d.groupby("method"):
            tab.append({"scope": scope, "method": meth, "group": g["group"].iloc[0], "n_cells": len(g),
                        "share_in_band": g["in_band"].mean(), "share_within_20pct": (g["abs_log"] <= np.log(1.2)).mean(),  # noqa: E501
                        "median_abs_log": g["abs_log"].median()})  # fmt: skip
    t1 = pd.DataFrame(tab).sort_values(["scope", "median_abs_log"])
    t1.to_csv(OUT / "heldout_g1_methods.csv", index=False)
    print(t1.to_string(index=False))
    # G2 at the primary epsilon and at every epsilon
    g2 = []
    if len(tests):
        t = tests[tests["reference"] == pm]
        for (fl, eps), g in t.groupby(["fleet", "eps"]):
            best = g.sort_values("recall_base", ascending=False).iloc[0]
            g2.append({"fleet": fl, "eps": eps, "best_baseline": best["baseline"], "recall_amr": best["recall_ref"],
                       "recall_best": best["recall_base"], "diff": best["diff"], "ci_lo": best["ci_lo"],
                       "ci_hi": best["ci_hi"], "noninferior_0.03": bool(best["ci_lo"] > -0.03),
                       "significantly_worse": bool(best["ci_hi"] < 0), "n_open_amr": best["n_open_ref"],
                       "n_open_best": best["n_open_base"], "reached": best["reached"]})  # fmt: skip
        pd.DataFrame(g2).to_csv(OUT / "heldout_g2.csv", index=False)
        print(pd.DataFrame(g2).to_string(index=False))
    (OUT / "heldout_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def mask() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run = read_run("jam_mask")
    d = pd.DataFrame(run["rows"])
    frozen = json.loads((OUT / "frozen.json").read_text())
    primary = f"amr_{frozen['amr_primary'].split('|')[0]}"
    d.to_csv(OUT / "mask_rows.csv", index=False)
    agg = d.groupby(["method", "matched_to"], dropna=False).agg(
        seeds=("seed", "nunique"), n_open=("n_open", "mean"), false_rate=("false_rate", "mean"),
        recall=("recall_persist", "mean"), recall_sd=("recall_persist", "std"), share=("share_days_alarm", "mean"),
        share_sd=("share_days_alarm", "std"), share_ge5=("share_days_alarm_ge5", "mean"),
    ).reset_index()  # fmt: skip
    agg.to_csv(OUT / "mask_methods.csv", index=False)
    print(agg.to_string(index=False))
    ref = d[(d["method"] == primary)].set_index("seed")
    out = []
    for (meth, _mt), g in d[d["matched_to"] == primary].groupby(["method", "matched_to"]):
        diff = (ref["recall_persist"] - g.set_index("seed")["recall_persist"]).dropna()
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        out.append(
            {
                "baseline": meth,
                "mean_diff_recall": diff.mean(),
                "ci_lo": diff.mean() - 2.093 * se,
                "ci_hi": diff.mean() + 2.093 * se,
                "seeds": len(diff),
            }
        )  # t(19) 97.5 %
    pd.DataFrame(out).to_csv(OUT / "mask_paired.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    {"design": design, "heldout": heldout, "mask": mask}[sys.argv[1]]()
