# type: ignore
# ruff: noqa: E501
"""Aggregate the ``bench_<fleet>`` runs: long tables, validity, matched recall, ranks, Friedman / Nemenyi, bench.md.

Reads the committed run files only (nothing is run, nothing is tuned): ``results/bench_<fleet>/<run>/result.json[.gz]``
(the latest run per fleet; a dirty run is an error). Writes ``results/bench/*.csv`` and ``research/results/bench.md``
(AI working note; the hand-written parts are in ``experiments/bench_notes.md`` and are copied verbatim).

Usage: ``uv run python experiments/bench_summarise.py``.
"""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "bench"
NOTE = ROOT / "research" / "results" / "bench.md"
HAND = Path(__file__).with_name("bench_notes.md")

EPS = (0.1, 0.25, 0.5, 1.0)
PRIMARY = 0.5
BAND = (0.5, 1.2)
CORE = ("hot_ho", "hot_design", "penmanshiel", "kelmarsh", "2107", "7333", "9068")
STATUS = ("care_b2", "care_c2")
BREADTH = ("lead",)
ALL = CORE + STATUS + BREADTH
PV = ("2107", "7333", "9068")
WIND = ("hot_ho", "hot_design", "penmanshiel", "kelmarsh")
LABEL = {
    "hot_ho": "HoT 2016-19", "hot_design": "HoT 2020-24", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh (N=6)",
    "2107": "PVDAQ 2107", "7333": "PVDAQ 7333", "9068": "PVDAQ 9068", "care_b2": "CARE B (status)",
    "care_c2": "CARE C (status)", "lead": "LEAD",
}  # fmt: skip
OURS = ("amr_fast", "amr_sb", "ticket_controller", "fm_frozen", "stack_fast")


def tiers() -> dict[str, str]:
    """Tier of every method / matched group (research/baselines.md section 3), from ``bench_core.methods()``."""
    spec = importlib.util.spec_from_file_location("bench_core_tiers", Path(__file__).with_name("bench_core.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out: dict[str, str] = {}
    for m in mod.methods():
        out[m.name] = m.tier
        out.setdefault(m.group or m.name, m.tier)
    return out


REFS = ("amr_fast", "ticket_controller", "fm_frozen")


def _meta_ok(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    if meta["git_dirty"]:
        raise SystemExit(f"dirty run {run}")
    return meta


def read_result(run: Path) -> dict:
    """result.json or result.json.gz of a run directory."""
    p = run / "result.json"
    if p.exists():
        return json.loads(p.read_text())
    with gzip.open(run / "result.json.gz", "rt") as fh:
        return json.loads(fh.read())


def load_run(fleet: str) -> tuple[dict, dict]:
    runs = sorted((RES / f"bench_{fleet}").glob("*"))
    if not runs:
        raise SystemExit(f"no run for {fleet}")
    run = runs[-1]
    meta = _meta_ok(run)
    data = read_result(run)
    return data, {"run": f"bench_{fleet}/{run.name}", **meta}


def long_table(results: dict[str, dict]) -> pd.DataFrame:
    recs = []
    for fl, r in results.items():
        for row in r["rows"]:
            m = row["metrics"]
            d = {
                "fleet": fl, "method": row["method"], "role": row["role"], "source": row["source"],
                "flag": row["flag"], "mode": row["mode"], "eps": row["eps"], "knob": row["knob"],
                "n_open": m["n_open"], "n_false": m["n_false"], "n_false_exempt": m["n_false_exempt"],
                "unit_years": m["unit_years"], "false_rate_raw": m["false_rate_raw"],
                "false_rate_exempt": m["false_rate_exempt"], "open_rate": m["open_rate"], "far_day": m["far_day"],
                "mar": m["mar"], "aad": m["aad"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                "ttd_median": m["ttd_median"], "ttd_p90": m["ttd_p90"], "n_episodes": m["n_episodes"],
                "n_detected": m["n_detected"], "rec_d1": m["recall_by_dur"]["1"],
                "rec_d26": m["recall_by_dur"]["2-6"], "rec_dge7": m["recall_by_dur"]["ge7"],
                "target": row["info"].get("target"), "ratio_open": row["info"].get("ratio"),
                "match_ok": row["info"].get("ok"),
            }  # fmt: skip
            nat = m.get("native", {})
            d["nmdd"] = nat.get("nmdd")
            cf = nat.get("cum_false", {})
            d["cum_final_ratio"] = cf.get("final_ratio")
            d["cum_max_ratio"] = cf.get("max_ratio")
            d["cum_share_above"] = cf.get("share_months_above")
            for h in ("1", "7", "14"):
                hz = nat.get("horizon", {}).get(h, {})
                for k in ("precision", "recall", "fpr", "n_hit", "n_fp", "n_onsets"):
                    d[f"h{h}_{k}"] = hz.get(k)
            d["topk"] = json.dumps(nat.get("topk", {}))
            d["ttd"] = json.dumps(m["ttd"])
            recs.append(d)
    return pd.DataFrame(recs)


def expand_published(df: pd.DataFrame) -> pd.DataFrame:
    """Nominal rows for every eps: published rows (eps None) are copied to each eps."""
    nom = df[df["mode"] == "nominal"]
    pub = df[df["mode"] == "published"]
    parts = [nom]
    for e in EPS:
        p = pub.copy()
        p["eps"] = e
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def validity(nom: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for (fl, me), g in nom.groupby(["fleet", "method"]):
        ratios, logs = [], []
        for e in EPS:
            r = g[g["eps"] == e].iloc[0]
            ratios.append(r["false_rate_exempt"] / e)
            logs.append(abs(np.log((r["n_false_exempt"] + 0.5) / (e * r["unit_years"]))))
        inb = [BAND[0] <= x <= BAND[1] for x in ratios]
        recs.append({"fleet": fl, "method": me, "cells_in_band": int(sum(inb)), "median_abs_log": float(np.median(logs)),
                     **{f"ratio_{e}": x for e, x in zip(EPS, ratios, strict=True)},
                     **{f"in_{e}": b for e, b in zip(EPS, inb, strict=True)}})  # fmt: skip
    v = pd.DataFrame(recs)
    v["score"] = -v["cells_in_band"] + v["median_abs_log"] / 1e3  # lexicographic: cells first, then median abs log
    return v


def rank_matrix(values: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    """fleets x methods -> ranks per fleet (1 = best), ties averaged."""
    return values.rank(axis=1, ascending=not higher_better, method="average")


def friedman(ranks_vals: pd.DataFrame, higher_better: bool, alpha: float = 0.05) -> dict:
    """ranks_vals: fleets x methods values (complete). Friedman chi2, Iman-Davenport F, Nemenyi CD."""
    n, k = ranks_vals.shape
    rk = rank_matrix(ranks_vals, higher_better)
    mean = rk.mean()
    chi2 = 12.0 * n / (k * (k + 1)) * (np.square(mean).sum() - k * (k + 1) ** 2 / 4.0)
    p_chi = float(stats.chi2.sf(chi2, k - 1))
    denom = n * (k - 1) - chi2
    f_id = (n - 1) * chi2 / denom if denom > 0 else float("inf")
    p_f = float(stats.f.sf(f_id, k - 1, (k - 1) * (n - 1))) if np.isfinite(f_id) else 0.0
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2.0)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    return {"n_fleets": n, "k_methods": k, "chi2": float(chi2), "p_chi2": p_chi, "iman_davenport_F": float(f_id),
            "p_F": p_f, "cd": cd, "mean_ranks": mean.sort_values().to_dict()}  # fmt: skip


def md_table(df: pd.DataFrame, floatfmt: dict[str, str] | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float | np.floating):
                cells.append("-" if np.isnan(v) else format(v, floatfmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def pooled_recall(df: pd.DataFrame, fleets: tuple[str, ...], mode: str, eps: float) -> pd.DataFrame:
    g = df[(df["mode"] == mode) & (df["eps"] == eps) & df["fleet"].isin(fleets)]
    recs = []
    for me, grp in g.groupby("method"):
        det = np.concatenate([np.asarray(json.loads(t)) for t in grp["ttd"]])
        recs.append({"method": me, "episodes": len(det), "recall_pooled": float((det >= 0).mean()),
                     "ttd_median_pooled": float(np.median(det[det >= 0])) if (det >= 0).any() else np.nan,
                     "ttd_p90_pooled": float(np.percentile(det[det >= 0], 90)) if (det >= 0).any() else np.nan})  # fmt: skip
    return pd.DataFrame(recs)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results, metas = {}, {}
    for fl in ALL:
        results[fl], metas[fl] = load_run(fl)
    df = long_table(results)
    df.drop(columns=["ttd"]).to_csv(OUT / "rows.csv.gz", index=False)
    nom = expand_published(df[df["mode"].isin(["nominal", "published"])])
    mat = df[df["mode"] == "matched"]
    val = validity(nom)
    val.to_csv(OUT / "validity.csv", index=False)
    tests = pd.DataFrame([{"fleet": fl, **t} for fl, r in results.items() for t in r["tests"]])
    tests.to_csv(OUT / "tests.csv", index=False)

    # ranking matrices ----------------------------------------------------------------------------------------
    flag = df.groupby(["fleet", "method"])["flag"].first()
    rv = val.pivot(index="fleet", columns="method", values="score")  # lower is better
    rvals = -rv  # higher better for rank_matrix
    rec_p = mat[mat["eps"] == PRIMARY].pivot(index="fleet", columns="method", values="recall")
    rec_all = mat.groupby(["fleet", "method"])["recall"].mean().unstack()
    # S3: methods that cannot alarm (zero openings on >= 5 of the 7 core fleets, eps 0.5 / published) leave every rank analysis
    zero = nom[nom["fleet"].isin(CORE) & (nom["eps"] == PRIMARY)].assign(zero=lambda d: d["n_open"] == 0)
    dead = sorted(zero.groupby("method")["zero"].sum().loc[lambda s: s >= 5].index)
    rvals, rec_p, rec_all = (x.drop(columns=[c for c in dead if c in x.columns]) for x in (rvals, rec_p, rec_all))
    okc = mat[mat["eps"] == PRIMARY].pivot(index="fleet", columns="method", values="match_ok")
    ranks: dict[str, pd.DataFrame] = {}
    for name, vals, hb in (
        ("validity", rvals, True),
        ("recall_matched", rec_p, True),
        ("recall_matched_alleps", rec_all, True),
    ):
        ranks[name] = rank_matrix(vals.loc[list(ALL)], hb)
        ranks[name].to_csv(OUT / f"rank_{name}_by_fleet.csv")
    scopes = {"core7": CORE, "pv": PV, "wind": WIND, "all10": ALL}
    mean_rank = {}
    for name in ranks:
        base = {"validity": rvals, "recall_matched": rec_p, "recall_matched_alleps": rec_all}[name]
        for sc, fl in scopes.items():
            mean_rank[(name, sc)] = rank_matrix(base.loc[list(fl)], True).mean()
    mr = pd.DataFrame(mean_rank)
    mr.columns = [f"{a}|{b}" for a, b in mr.columns]
    mr = mr.reindex(sorted(set(df["method"])))  # cannot-alarm methods stay in the tables with no rank
    mr.to_csv(OUT / "mean_ranks.csv")

    fr = []
    cd_inputs: dict[str, dict] = {}
    TIER = tiers()
    head_all = tuple(m for m in set(rvals.columns) | set(rec_p.columns) if m in OURS or TIER.get(m) == "A")
    for name, base, head in (("validity", rvals, head_all), ("recall_matched", rec_p, head_all),
                             ("recall_matched_alleps", rec_all, head_all)):  # fmt: skip
        for sc in ("core7", "all10"):
            for subset, cols in (("all", list(base.columns)), ("headline", [c for c in head if c in base.columns])):
                v = base.loc[list(scopes[sc]), cols]
                res = friedman(v, True)
                fr.append(
                    {
                        "metric": name,
                        "scope": sc,
                        "subset": subset,
                        **{k: v_ for k, v_ in res.items() if k != "mean_ranks"},
                    }
                )
                cd_inputs[f"{name}|{sc}|{subset}"] = {k: v_ for k, v_ in res.items()}
    frd = pd.DataFrame(fr)
    frd.to_csv(OUT / "friedman.csv", index=False)
    (OUT / "cd_inputs.json").write_text(json.dumps(cd_inputs, indent=1))

    # md --------------------------------------------------------------------------------------------------------
    L: list[str] = []
    L.append("# bench: unified benchmark, every method on every labelled fleet (AI working note)\n")
    L.append(
        "> AI working note (`research/AI_USE.md`, not edited here); not paper text. Generated by "
        "`uv run python experiments/bench_summarise.py` from the committed run files `results/bench_<fleet>/` only; "
        "the hand-written parts are `experiments/bench_notes.md`. Protocol (committed before the runs): "
        "`experiments/bench_protocol.md`. Machine-readable copies: `results/bench/*.csv`.\n"
    )
    L.append(HAND.read_text() if HAND.exists() else "(bench_notes.md missing)\n")
    # inventory
    L.append("## 1. Fleets, runs and in-sample flags\n")
    inv = []
    for fl in ALL:
        r = results[fl]
        flags = df[df["fleet"] == fl].groupby("method")["flag"].first()
        inv.append({"fleet": LABEL[fl], "domain": r["domain"], "labels": r["label_type"], "history ends": r["hist_end"],
                    "monitored to": r["mon_end"], "units": r["n_units"], "unit-years": r["unit_years"],
                    "episodes scored": r["n_episodes"], "1 d / 2-6 d / >=7 d": "/".join(str(r["n_by_dur"][k]) for k in ("1", "2-6", "ge7")),
                    "IS cells (methods)": ", ".join(sorted(flags[flags == "IS"].index)) or "-",
                    "DA cells (methods)": ", ".join(sorted(flags[flags == "DA"].index)) or "-",
                    "run": metas[fl]["run"].split("/")[1]})  # fmt: skip
    L.append(md_table(pd.DataFrame(inv), {"unit-years": ".0f"}) + "\n")
    L.append(
        "IS = the method's config was selected on this fleet (in-sample); DA = design-adjacent (developed or "
        "evaluated earlier on this fleet's data, config not selected on these labels). Both stay flagged below "
        "(`*` = IS, `~` = DA after the method name). All runs clean (`git_dirty` false), commits: "
        + ", ".join(sorted({m["git_commit"][:7] for m in metas.values()}))
        + ".\n"
    )

    def tag(fl: str, me: str) -> str:
        f = flag.get((fl, me), "")
        return {"IS": "*", "DA": "~"}.get(f, "")

    # per-fleet nominal tables
    L.append(f"## 2. Per-fleet tables at eps = {PRIMARY} (nominal: published / eps-mapped calibration)\n")
    L.append(
        "`false/uy raw` counts every opening outside a labelled episode; `exempt` drops unlabelled commanded / grid / "
        "environment / unavailable stops where a status log exists (HoT, Penmanshiel, Kelmarsh; elsewhere "
        "exempt = raw). `ratio` = exempt / eps; `in band` = cells of the 4 eps inside the band [0.5, 1.2] x eps (the band and the grid are OURS; the field's criterion is one-sided, section 14). Recall by duration bin: "
        "1 d / 2-6 d / >=7 d. `published` operating points do not depend on eps.\n"
    )
    for fl in ALL:
        g = nom[(nom["fleet"] == fl) & (nom["eps"] == PRIMARY)].copy()
        v = val[val["fleet"] == fl].set_index("method")
        g["method"] = [m + tag(fl, m) for m in g["method"]]
        g["in band (ours)"] = [int(v.loc[m.rstrip("*~"), "cells_in_band"]) for m in g["method"]]
        g["ratio"] = g["false_rate_exempt"] / PRIMARY
        g["recall by dur"] = [
            f"{a:.2f} / {b:.2f} / {c:.2f}".replace("nan", "-")
            for a, b, c in zip(g["rec_d1"], g["rec_d26"], g["rec_dge7"], strict=True)
        ]
        g["TTD med / P90"] = [
            f"{a:.0f} / {b:.0f}".replace("nan", "-") for a, b in zip(g["ttd_median"], g["ttd_p90"], strict=True)
        ]
        t = g[
            [
                "method",
                "role",
                "n_open",
                "false_rate_raw",
                "false_rate_exempt",
                "ratio",
                "in band (ours)",
                "far_day",
                "mar",
                "aad",
                "recall",
                "precision",
                "f1",
                "TTD med / P90",
                "recall by dur",
            ]
        ]
        t = t.rename(
            columns={
                "n_open": "openings",
                "false_rate_raw": "false/uy raw",
                "false_rate_exempt": "false/uy exempt",
                "far_day": "day FAR",
                "mar": "MAR",
                "aad": "AAD (d)",
                "f1": "F1",
            }
        )
        L.append(
            f"**{LABEL[fl]}** ({results[fl]['n_units']} units, {results[fl]['unit_years']:.0f} unit-years, {results[fl]['n_episodes']} scored episodes)\n"
        )
        L.append(md_table(t, {"ratio": ".2f", "AAD (d)": ".1f"}) + "\n")

    # validity matrix
    L.append(
        "## 3. Rate validity (cells in the band [0.5, 1.2] x eps of OURS, of 4 eps of OURS; exempt false rate; the field's one-sided criterion is in section 14)\n"
    )
    pv = val.pivot(index="method", columns="fleet", values="cells_in_band")[list(ALL)]
    pv.columns = [LABEL[c] for c in pv.columns]
    pv["in band, core7 (ours, of 28)"] = val[val["fleet"].isin(CORE)].groupby("method")["cells_in_band"].sum()
    pv["mean rank core7"] = mr.loc[pv.index, "validity|core7"]
    pv["mean rank PV"] = mr.loc[pv.index, "validity|pv"]
    pv["mean rank wind"] = mr.loc[pv.index, "validity|wind"]
    pv = pv.sort_values("mean rank core7").reset_index()
    pv.insert(1, "tier", [TIER.get(m, "C") for m in pv["method"]])
    pv["method"] = [m + ("" if not any(flag.get((f, m)) == "IS" for f in ALL) else "*") for m in pv["method"]]
    L.append(md_table(pv, {"mean rank core7": ".1f", "mean rank PV": ".1f", "mean rank wind": ".1f"}) + "\n")
    L.append(
        "`*` = in-sample on at least one fleet (see section 1; the per-fleet cells are flagged in section 2). Ranks: "
        "cells in band first, ties by the median absolute log ratio; 1 = best.\n"
    )

    # matched recall
    L.append(
        f"## 4. Detection at matched rate (total openings = eps x unit-years, eps = {PRIMARY}; knob bisected, label-free)\n"
    )
    L.append(
        "Cell = episode recall; `*` in-sample, `~` design-adjacent, `!` match not ok (realised openings outside "
        "[0.8, 1.25] x target: the knob cannot reach it). Ranks over all methods with a knob that can alarm (methods with zero openings on >= 5 of 7 core fleets are shown without a rank); ties averaged. A `!` cell is ranked on the recall it realised, so it is favoured when the match overshoots (ali_peer_index: its silent-day rule alarms on every gap day and puts a floor under the openings) and disfavoured when it undershoots.\n"
    )
    m5 = mat[mat["eps"] == PRIMARY]
    cells = m5.pivot(index="method", columns="fleet", values="recall")[list(ALL)]
    out_rows = []
    for me in cells.index:
        row = {"method": me}
        for fl in ALL:
            rr = m5[(m5["fleet"] == fl) & (m5["method"] == me)].iloc[0]
            row[LABEL[fl]] = f"{rr['recall']:.3f}{tag(fl, me)}{'' if rr['match_ok'] else '!'}"
        row["mean rank core7"] = mr.loc[me, "recall_matched|core7"]
        row["mean rank PV"] = mr.loc[me, "recall_matched|pv"]
        row["mean rank wind"] = mr.loc[me, "recall_matched|wind"]
        row["mean rank all10"] = mr.loc[me, "recall_matched|all10"]
        row["mean rank core7 (all eps)"] = mr.loc[me, "recall_matched_alleps|core7"]
        row["not-ok cells (core7, eps .5)"] = int((~okc.loc[list(CORE), me].astype(bool)).sum())
        out_rows.append(row)
    t4 = pd.DataFrame(out_rows).sort_values("mean rank core7")
    t4.insert(1, "tier", [TIER.get(m, "C") for m in t4["method"]])
    L.append(md_table(t4, {c: ".1f" for c in t4.columns if c.startswith("mean rank")}) + "\n")

    # friedman
    L.append("## 5. Friedman / Nemenyi critical-difference analysis\n")
    L.append(
        "Fleets are the blocks (7 core fleets; all 10 as a sensitivity), methods the treatments, alpha = 0.05, Nemenyi "
        "CD = q_alpha sqrt(k(k+1)/(6N)). `headline` = our families plus the Tier A competitors of research/baselines.md, re-ranked within "
        "the subset. Figures: `results/bench/cd_*.svg`.\n"
    )
    show = frd.copy()
    L.append(
        md_table(
            show[
                [
                    "metric",
                    "scope",
                    "subset",
                    "n_fleets",
                    "k_methods",
                    "chi2",
                    "p_chi2",
                    "iman_davenport_F",
                    "p_F",
                    "cd",
                ]
            ],
            {"chi2": ".1f", "p_chi2": ".4f", "iman_davenport_F": ".2f", "p_F": ".4f", "cd": ".1f"},
        )
        + "\n"
    )

    # top / PV vs wind
    L.append("### Winners by domain (matched recall, eps = 0.5, mean rank; lower is better)\n")
    wt = []
    for sc, lab in (("pv", "PV (3 fleets)"), ("wind", "wind (4 fleets)"), ("core7", "core (7)")):
        s = mr[f"recall_matched|{sc}"].sort_values()
        wt.append({"scope": lab, "top 5 (mean rank)": "; ".join(f"{k} {v:.1f}" for k, v in s.head(5).items()),
                   "ours: best (mean rank)": "; ".join(f"{k} {s[k]:.1f}" for k in OURS if k in s.index)})  # fmt: skip
    L.append(md_table(pd.DataFrame(wt)) + "\n")
    wv = []
    for sc, lab in (("pv", "PV"), ("wind", "wind"), ("core7", "core")):
        s = mr[f"validity|{sc}"].sort_values()
        wv.append(
            {"scope": lab, "top 5 rate validity (mean rank)": "; ".join(f"{k} {v:.1f}" for k, v in s.head(5).items())}
        )
    L.append(md_table(pd.DataFrame(wv)) + "\n")

    # paired tests
    L.append(f"## 6. Paired bootstrap at matched rate (eps = {PRIMARY}; unit-blocked, 2000)\n")
    L.append(
        "diff = recall(reference) - recall(method); the interval excludes 0 when the reference is significantly "
        "better (positive) or worse (negative). Per reference and fleet: the methods with the highest matched recall "
        "and the count of methods the reference beats / loses to significantly. Full list: `results/bench/tests.csv`.\n"
    )
    tp = tests[tests["eps"] == PRIMARY]
    rows6 = []
    for ref in REFS:
        for fl in ALL:
            g = tp[(tp["reference"] == ref) & (tp["fleet"] == fl)]
            if g.empty:
                continue
            gok = g[g["ok_method"].astype(bool)]  # best among the methods whose match is ok (an overshoot is not a win)
            best = (gok if len(gok) else g).sort_values("diff").iloc[0]
            rows6.append({"reference": ref, "fleet": LABEL[fl], "recall ref": g["recall_ref"].iloc[0],
                          "best method": best["method"] + tag(fl, best["method"]), "its recall": best["recall_method"],
                          "diff [95% CI]": f"{best['diff']:+.3f} [{best['ci_lo']:+.3f}, {best['ci_hi']:+.3f}]",
                          "methods significantly better": int((gok["ci_hi"] < 0).sum()),
                          "methods significantly worse": int((gok["ci_lo"] > 0).sum()), "methods tested (match ok)": len(gok)})  # fmt: skip
    L.append(md_table(pd.DataFrame(rows6)) + "\n")

    # pooled by duration
    L.append(f"## 7. Detection by duration and delay, pooled over the 7 core fleets (matched rate, eps = {PRIMARY})\n")
    pr = pooled_recall(df, CORE, "matched", PRIMARY)
    dur = {}
    for me, grp in mat[(mat["eps"] == PRIMARY) & mat["fleet"].isin(CORE)].groupby("method"):
        d = {}
        for lab, col in (("1 d", "rec_d1"), ("2-6 d", "rec_d26"), (">=7 d", "rec_dge7")):
            nn = []
            for fl in grp["fleet"]:
                nn.append(results[fl]["n_by_dur"]["1" if lab == "1 d" else "2-6" if lab == "2-6 d" else "ge7"])
            nn = np.asarray(nn, float)
            vv = grp[col].to_numpy(float)
            msk = ~np.isnan(vv)
            d[lab] = float((vv[msk] * nn[msk]).sum() / nn[msk].sum()) if nn[msk].sum() else np.nan
        dur[me] = d
    pr = pr.merge(pd.DataFrame(dur).T.reset_index().rename(columns={"index": "method"}), on="method").sort_values(
        "recall_pooled", ascending=False
    )
    L.append(
        md_table(
            pr,
            {
                "recall_pooled": ".3f",
                "ttd_median_pooled": ".1f",
                "ttd_p90_pooled": ".1f",
                "1 d": ".3f",
                "2-6 d": ".3f",
                ">=7 d": ".3f",
            },
        )
        + "\n"
    )

    # matched details per eps
    L.append(
        "## 8. Matched-rate recall for every eps (core 7 fleets, mean over fleets; ok = matched cells within [0.8, 1.25] x target)\n"
    )
    rows8 = []
    for me, grp in mat[mat["fleet"].isin(CORE)].groupby("method"):
        row = {"method": me}
        for e in EPS:
            gg = grp[grp["eps"] == e]
            row[f"recall eps {e}"] = float(gg["recall"].mean())
            row[f"ok eps {e}"] = int(gg["match_ok"].astype(bool).sum())
        rows8.append(row)
    t8 = pd.DataFrame(rows8).sort_values("recall eps 0.5", ascending=False)
    L.append(md_table(t8, {c: ".3f" for c in t8.columns if c.startswith("recall")}) + "\n")
    # transferred metrics -------------------------------------------------------------------------------------
    L.append("## 9. Competitors' own metrics, transferred to our open fleets (nominal / published operating point)\n")
    L.append(
        "Each competitor scored on the metric of its own paper, on our fleets (the data of the papers are private, so these are "
        "protocols transferred, not reproductions). Eps = 0.5 for the eps-mapped rows. NMDD: mean over episodes of "
        "min(delay, length) / length, a miss counting 1 (OURS: our reading of Farouq's normalisation). Cumulative false alarms: "
        "final cumulative false openings over the line eps x t (Farouq, Fig. 12; the pooling over units and the use of OUR eps instead of the competitor's design rate are ours, see section 15 for the design-rate version), and the share of months above the line. "
        "Horizon P / R / FPR (Gabel): unit-day precision of alarms followed by an episode onset within h days, recall = onsets "
        "preceded by an alarm within h days, FPR over healthy unit-days; mean over the 7 core fleets.\n"
    )
    nn = nom[(nom["eps"] == PRIMARY) & nom["fleet"].isin(CORE)]
    rows9 = []
    for me, g in nn.groupby("method"):
        row = {
            "method": me,
            "tier": TIER.get(me, "C"),
            "NMDD": g["nmdd"].mean(),
            "cum FA final / line": g["cum_final_ratio"].mean(),
            "months above line": g["cum_share_above"].mean(),
        }
        for h in ("1", "7", "14"):
            row[f"P@{h}d"] = g[f"h{h}_precision"].mean()
            row[f"R@{h}d"] = g[f"h{h}_recall"].mean()
            row[f"FPR@{h}d"] = g[f"h{h}_fpr"].mean()
        rows9.append(row)
    t9 = pd.DataFrame(rows9).sort_values(["tier", "NMDD"])
    t9.to_csv(OUT / "native_metrics_core7.csv", index=False)
    L.append(md_table(t9, {c: ".3f" for c in t9.columns if c not in ("method", "tier")}) + "\n")
    L.append("### Top-k accuracy of the daily report (Zhao 2019), methods with a score, fleets with >= 2k units\n")
    tk = []
    for fl in ("7333", "2107", "9068", "hot_ho", "hot_design"):
        g = nom[(nom["fleet"] == fl) & (nom["eps"] == PRIMARY) & (nom["topk"] != "{}")]
        for _, r in g.iterrows():
            d = json.loads(r["topk"])
            tk.append({"fleet": LABEL[fl], "method": r["method"], **{f"top-{k}": v["accuracy"] for k, v in d.items()}})
    if tk:
        tkd = pd.DataFrame(tk)
        tkd.to_csv(OUT / "topk.csv", index=False)
        L.append(md_table(tkd, {c: ".3f" for c in tkd.columns if c.startswith("top-")}) + "\n")
    L.append(
        "Per-class event recall: every label set here has a single class (fault / outage / status), so the per-class "
        "precision / recall of Severiano 2026 is the episode recall and precision of the tables above.\n"
    )

    # ADT_delta -----------------------------------------------------------------------------------------------
    adt_dir = sorted((RES / "bench_adt").glob("*")) if (RES / "bench_adt").exists() else []
    if adt_dir:
        meta_adt = _meta_ok(adt_dir[-1])
        ra = read_result(adt_dir[-1])
        ad = pd.DataFrame(ra["rows"])
        L.append("## 10. Skomedal protocol: ADT_delta on PVDAQ 9069 (open fleet; not a reproduction)\n")
        L.append(
            f"{ra['protocol']}. Step faults of delta x MAD_j from day 366, 2 strings per delta per seed, 5 seeds; follow-up "
            f"{ra['follow_up_days']} days. Mean days to the first alarm over detected strings (FN = share undetected). Run "
            f"`bench_adt/{adt_dir[-1].name}`, commit {meta_adt['git_commit'][:7]}.\n"
        )
        ad["m"] = ad["method"] + " (" + ad["mode"] + ")"
        piv = ad.pivot_table(index="m", columns="delta", values="adt_days")
        pf = ad.pivot_table(index="m", columns="delta", values="fn_rate")
        piv["FN (all delta)"] = pf.mean(axis=1)
        piv = piv.reset_index()
        piv.columns = [str(c) if not isinstance(c, str) else c for c in piv.columns]
        piv.to_csv(OUT / "adt.csv", index=False)
        L.append(
            md_table(
                piv, {c: ".1f" for c in piv.columns if c not in ("m", "FN (all delta)")} | {"FN (all delta)": ".2f"}
            )
            + "\n"
        )
        cl = pd.DataFrame([{"operating point": k.replace("|", " / "), **v} for k, v in ra["clean"].items()])
        L.append("Clean-fleet openings per operating point (eps = 0.5 target):\n")
        L.append(md_table(cl, {"open_rate": ".2f", "knob": ".3g"}) + "\n")

    # Ali protocol --------------------------------------------------------------------------------------------
    ali = {}
    for fl in ("2107", "7333", "9069"):
        d = sorted((RES / f"ali_{fl}").glob("*")) if (RES / f"ali_{fl}").exists() else []
        if d:
            m = _meta_ok(d[-1])
            ali[fl] = (read_result(d[-1]), m, d[-1].name)
    if ali:
        L.append(
            "## 11. Ali protocol on open hourly PV fleets (not a reproduction: the paper's Calgary data are restricted)\n"
        )
        L.append(
            "The fault-injection benchmark of `anomaly4.py` (c3c128a): 6 fault kinds, 240 injected events per repetition, 5 "
            "repetitions (seed 1), the 99th-percentile (1 % day) threshold of each score on the unperturbed assessable days "
            "of the evaluation window (days after the first year), AP / day precision / recall / event recall on the UB "
            "set (reporting days plus injected days). Deviations from the code: see `experiments/ali_core.py`. Mean over "
            "repetitions.\n"
        )
        for fl, (ra, m, name) in ali.items():
            r = pd.DataFrame(ra["rows"])
            g = (
                r.groupby("method")[
                    [
                        "AP_ub",
                        "AP_nonoutage_ub",
                        "AP_lb",
                        "precision_ub",
                        "recall",
                        "event_recall",
                        "alarm_rate_ub",
                        "persistence",
                        "ev_outage",
                        "ev_derate50",
                        "ev_derate25",
                        "ev_shading",
                        "ev_gradual",
                        "ev_clipping",
                        "chance_ub",
                    ]
                ]
                .mean()
                .reset_index()
                .sort_values("AP_ub", ascending=False)
            )
            g.to_csv(OUT / f"ali_{fl}.csv", index=False)
            L.append(
                f"**Ali protocol on fleet {fl}** ({ra['meta']['n_units']} units, {ra['meta']['n_days']} days, window from "
                f"{ra['meta']['start_day']}; run `ali_{fl}/{name}`, commit {m['git_commit'][:7]}; chance AP = day base rate "
                f"{g['chance_ub'].iloc[0]:.4f})\n"
            )
            L.append(md_table(g.drop(columns="chance_ub")) + "\n")
    L.append("## 12. Not applicable / not run\n")
    na = results[CORE[0]].get("not_applicable", {})
    for k, v in na.items():
        L.append(f"- `{k}`: {v}")
    L.append("")
    L.append("## 13. Provenance\n")
    L.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "run": m["run"],
                        "commit": m["git_commit"][:7],
                        "dirty": m["git_dirty"],
                        "started": m["started"],
                        "finished": m["finished"],
                    }
                    for m in metas.values()
                ]
            )
        )
        + "\n"
    )
    # opponent fixes (F1-F3, S1-S4, S6-S8): tables from stored runs, see bench_fixes.py
    spec = importlib.util.spec_from_file_location("bench_fixes", Path(__file__).with_name("bench_fixes.py"))
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    fx_out, fx_L, _ = fx.build(results)
    for k, v in fx_out.items():
        v.to_csv(OUT / f"{k}.csv", index=False)
    L += fx_L
    NOTE.write_text("\n".join(L))
    print("wrote", NOTE, file=sys.stderr)


_ = importlib
if __name__ == "__main__":
    main()
