# type: ignore
# ruff: noqa: E501
"""Tables for the opponent's required fixes (F1-F3, S1-S4, S6-S8) from STORED runs only.

Reads ``results/bench_<fleet>/``, ``results/bench_fixfold/``, ``results/jam_mask_fix/`` (latest clean run each);
nothing is run and nothing is tuned. ``build()`` returns (csv tables, markdown sections); ``bench_summarise.py`` writes
them into ``research/results/bench.md`` and ``results/bench/fixes_*.csv``. Every measure, band or grid of ours is labelled
"ours" next to the field's own criterion.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"


def _bs():
    spec = importlib.util.spec_from_file_location("bench_summarise_fx", HERE / "bench_summarise.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bs = _bs()
EPS, CORE, PV, WIND, LABEL, ALL = bs.EPS, bs.CORE, bs.PV, bs.WIND, bs.LABEL, bs.ALL
BAND = (0.5, 1.2)  # OURS
UNRESOLVABLE_MU = 6.0  # expected false alarms below which a cell is unresolvable (theory_controller 12.2; ours)

# ── static facts ─────────────────────────────────────────────────────────────────────────────────────────────
PAPER = {
    "skomedal_pub": "Skomedal", "skomedal_eps": "Skomedal", "skomedal": "Skomedal", "leloux_pub": "Leloux",
    "leloux_gauss": "Leloux", "leloux": "Leloux", "cosmo": "COSMO (Rogvaldsson)", "cosmo_std": "COSMO (Rogvaldsson)",
    "cosmo_pub": "COSMO (Rogvaldsson)", "farouq_730": "Farouq", "farouq_exp": "Farouq", "rule_xy": "Severiano",
    "cambron_ewma": "Cambron", "papatheou_evs": "Papatheou", "ali_peer_index": "Ali", "sign_test": "Gabel",
    "zhao2019": "Zhao",
}  # fmt: skip
POSITIONING = ("safeband_pub", "safeband_eps", "safeband")
PUBLISHED_MECHANISM = ("aci", "conformal_pid", "shin_cfar", "martinez_gil", "bridges_threshold")
REPS = {  # pre-declared: lowest baselines.md rank of Tier A in the class; ours = the pre-registered primary config
    "SPC chart on the peer residual": "skomedal", "static type-I peer limit": "leloux", "fleet-pooled z": "cosmo",
    "peer index with a day budget": "ali_peer_index", "peer-median rule": "rule_xy",
    "ours: adaptive model + fixed rule": "amr_fast", "ours: alarm-count controller": "ticket_controller",
    "ours: fleet monitor": "fm_frozen",
}  # fmt: skip
DAYS = 365.25
DESIGN = {  # method -> (design false alarms per unit-year, per-test level or None, source / conversion)
    "papatheou_evs": (0.01 * DAYS, 0.01, "alpha = 0.01 per day (99 % EVS limit, Papatheou 2015; baselines.md 1.1 no. 8): 0.01 x 365.25 daily tests"),
    "ali_peer_index": (0.01 * DAYS, 0.01, "1 % day budget (Ali 2026 code docstring, anomaly4.py c3c128a): 0.01 x 365.25 days"),
    "leloux_pub": (0.003 * DAYS, 0.003, "type-I error 0.3 % per test (Leloux 2014 sec. 3.2): 0.003 x 365.25 daily tests"),
    "cosmo_pub": (0.1, None, "< 1 false alarm per 10 years per signal (Rogvaldsson 2018, p. 363): 0.1 per unit-year (one signal per unit here)"),
    "skomedal_pub": (-math.log(0.99) / 10.0, None, "false alarms in < 1 % of units over 10 years (Skomedal 2021 sec. III-F): -ln(0.99)/10 = 0.001005 per unit-year (the code's skomedal_pub is the observable surrogate 'zero replayed false tickets on the history')"),
}  # fmt: skip
NOT_APPLICABLE = {
    "sign_test": "no rate target usable: alpha = 0.01 bound needs 5-min aggregates; never alarms on daily data",
    "farouq_730": "Farouq's eps = 0.01 per test is a design rate (x 365.25 = 3.65 per unit-year on daily tests, 87.7 on hourly), but the published calibration cannot alarm on daily data (smallest p 1/22 > 0.01) and this row runs at OUR eps mapping: no design rate to score",
    "farouq_exp": "as farouq_730",
    "zhao2019": "no rate target (daily report ranked by LAI; top-k accuracy is its metric)",
    "rule_xy": "no rate target stated (thresholds 'empirically tuned', Severiano 2026; baselines.md 1.1 no. 11): added by the author of this note, not in the opponent's list",
    "cambron_ewma": "no false-alarm target published; implied chart rate computed below (an implied, not published, rate)",
}  # fmt: skip
ONDELAY = {  # on-delay n in valid days (code-verified); None = not an n-run rule
    "amr_fast": 5, "amr_sb": 5, "ticket_controller": 2, "stack_fast": 2, "fm_frozen": 3, "peers_leloux": 3, "leloux": 1,
    "skomedal": 1, "ali_peer_index": 1, "papatheou_evs": 1, "cambron_ewma": 1, "cosmo": 1, "rule_xy": 3,
}  # fmt: skip


def latest(name: str) -> tuple[dict, Path]:
    runs = sorted((RES / name).glob("*"))
    run = runs[-1]
    bs._meta_ok(run)
    return bs.read_result(run), run


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────
def frame(results: dict[str, dict]) -> pd.DataFrame:
    recs = []
    for fl, r in results.items():
        for row in r["rows"]:
            m = row["metrics"]
            recs.append({
                "fleet": fl, "method": row["method"], "mode": row["mode"], "eps": row["eps"], "role": row["role"],
                "n_open": m["n_open"], "n_false": m["n_false"], "n_false_exempt": m["n_false_exempt"],
                "uy": m["unit_years"], "n_ep": m["n_episodes"], "n_det": m["n_detected"], "recall": m["recall"],
                "far_day": m["far_day"], "n_normal": m["n_normal"], "ttd": m["ttd"], "fbm": m["false_by_month"],
                "uybm": m["unit_years_by_month"], "ok": row["info"].get("ok"),
            })  # fmt: skip
    return pd.DataFrame(recs)


def nominal(R: pd.DataFrame) -> pd.DataFrame:
    """Nominal rows for every eps (published rows copied to each eps)."""
    nom = R[R["mode"] == "nominal"]
    pub = R[R["mode"] == "published"]
    parts = [nom]
    for e in EPS:
        p = pub.copy()
        p["eps"] = e
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    return bs.md_table(df, fmt or {})


# ── F1 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def poisson_oracle(uy: float, eps: float) -> dict:
    mu = eps * uy
    lo = math.ceil(BAND[0] * mu - 1e-9)
    hi = math.floor(BAND[1] * mu + 1e-9)
    p_band = float(stats.poisson.cdf(hi, mu) - stats.poisson.cdf(lo - 1, mu)) if hi >= lo else 0.0
    return {"mu": mu, "p_band": p_band, "p_le_eps": float(stats.poisson.cdf(math.floor(mu + 1e-9), mu)),
            "p_le_12eps": float(stats.poisson.cdf(hi, mu)), "unresolvable": bool(mu < UNRESOLVABLE_MU)}  # fmt: skip


def f1_tables(R: pd.DataFrame, results: dict, tier: dict[str, str]) -> tuple[dict, list[str]]:
    nom = nominal(R[R["fleet"].isin(CORE)])
    orc = []
    for fl in CORE:
        uy = results[fl]["unit_years"]
        for e in EPS:
            orc.append({"fleet": fl, "eps": e, "uy": uy, **poisson_oracle(uy, e)})
    orc = pd.DataFrame(orc)
    cell = nom.copy()
    cell["ratio"] = cell["n_false_exempt"] / (cell["eps"] * cell["uy"])
    cell = cell.merge(
        orc[["fleet", "eps", "mu", "p_band", "p_le_eps", "p_le_12eps", "unresolvable"]], on=["fleet", "eps"]
    )
    cell["in_band"] = (cell["ratio"] >= BAND[0]) & (cell["ratio"] <= BAND[1])
    cell["le_eps"] = cell["ratio"] <= 1.0
    cell["le_12"] = cell["ratio"] <= 1.2
    rec5 = cell[cell["eps"] == 0.5].groupby("method")["recall"].mean()
    rows = []
    for me, g in cell.groupby("method"):
        rs = g[~g["unresolvable"]]
        rows.append({
            "method": me, "tier": tier.get(me, "C"), "in band (ours, of 28)": int(g["in_band"].sum()),
            "<= eps (field, of 28)": int(g["le_eps"].sum()), "<= 1.2 eps (field, of 28)": int(g["le_12"].sum()),
            "in band, resolvable (of 27)": int(rs["in_band"].sum()),
            "share of oracle ceiling (ours)": g["in_band"].sum() / orc["p_band"].sum(),
            "mean recall eps 0.5": rec5.get(me, np.nan), "near-blind (recall < 0.05)": bool(rec5.get(me, 1) < 0.05),
        })  # fmt: skip
    meth = pd.DataFrame(rows).sort_values("in band (ours, of 28)", ascending=False)
    ceil = {"p_band": orc["p_band"].sum(), "p_le_eps": orc["p_le_eps"].sum(), "p_le_12": orc["p_le_12eps"].sum(),
            "p_band_res": orc.loc[~orc["unresolvable"], "p_band"].sum()}  # fmt: skip
    L = ["## 14. F1: the rate criterion, the field's one-sided form and the Poisson oracle ceiling\n"]
    L.append(
        "The two-sided band [0.5, 1.2] x eps and the eps grid {0.1, 0.25, 0.5, 1} are **ours** (the v4 bar of our own method paper). "
        "The field's criterion (Rogvaldsson 2018, Skomedal 2021, Leloux 2014, Farouq 2022) is a ceiling on the false-alarm rate, "
        "so the one-sided forms are reported next to it: realised false rate (exempt) <= eps, and <= 1.2 eps. "
        "**Oracle ceiling (ours)**: for each fleet x eps the probability that a perfectly calibrated i.i.d. method (false openings ~ Poisson(eps x unit-years)) "
        "lands in the band, given the exposure; summed over the 28 cells it is the number of cells such an oracle would be expected to pass. "
        "A cell with fewer than 6 expected false alarms (the information limit of `theory_controller.md` 12.2; ours) is marked **unresolvable**.\n"
    )
    o = orc.copy()
    o["fleet"] = [LABEL[f] for f in o["fleet"]]
    o["unresolvable"] = np.where(o["unresolvable"], "UNRESOLVABLE", "-")
    L.append(
        md(
            o.rename(
                columns={
                    "mu": "expected false alarms",
                    "p_band": "P(in band) oracle (ours)",
                    "p_le_eps": "P(<= eps) oracle",
                    "p_le_12eps": "P(<= 1.2 eps) oracle",
                }
            ),
            {
                "uy": ".0f",
                "expected false alarms": ".1f",
                "P(in band) oracle (ours)": ".2f",
                "P(<= eps) oracle": ".2f",
                "P(<= 1.2 eps) oracle": ".2f",
            },
        )
        + "\n"
    )
    L.append(
        f"Oracle expectation over the 28 core cells: **{ceil['p_band']:.1f}** cells in band (ours), {ceil['p_le_eps']:.1f} cells <= eps, "
        f"{ceil['p_le_12']:.1f} cells <= 1.2 eps (a calibrated method also fails the one-sided test by chance about half the time at the exact target). "
        f"Excluding the unresolvable cells ({int(orc['unresolvable'].sum())}: Kelmarsh at eps = 0.1): {ceil['p_band_res']:.1f} of 27.\n"
    )
    L.append(
        "Per method (core 7 fleets x 4 eps, exempt false rate; published rows are repeated at every eps). `near-blind`: mean nominal recall at eps = 0.5 below 0.05, so passing the one-sided test is cheap.\n"
    )
    L.append(md(meth, {"share of oracle ceiling (ours)": ".2f", "mean recall eps 0.5": ".3f"}) + "\n")
    return (
        {"fixes_f1_oracle": orc, "fixes_f1_methods": meth, "fixes_f1_cells": cell.drop(columns=["ttd", "fbm", "uybm"])},
        L,
        ceil,
        meth,
    )


# ── F2 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def cambron_implied(n: int = 3_000_000, lam: float = 0.3, k: float = 3.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(n)
    z = np.empty(n)
    acc = 0.0
    for i in range(n):
        acc = lam * d[i] + (1 - lam) * acc
        z[i] = acc
    lim = k * math.sqrt(lam / (2 - lam))
    a = z[1000:] > lim
    starts = a & ~np.concatenate([[False], a[:-1]])
    return {"alarm_day_share": float(a.mean()), "openings_per_uy": float(starts.mean() * DAYS),
            "alarm_days_per_uy": float(a.mean() * DAYS)}  # fmt: skip


def f2_tables(R: pd.DataFrame, results: dict, old_cum: dict) -> tuple[dict, list[str]]:
    pub = R[(R["mode"] == "published") & R["fleet"].isin(CORE)]
    cam = cambron_implied()
    design = dict(DESIGN)
    design["cambron_ewma"] = (
        cam["openings_per_uy"],
        None,
        f"IMPLIED, not published: one-sided EWMA lambda 0.3, 3 sigma limit, iid N(0,1) input, simulated 3e6 days: {cam['openings_per_uy']:.3f} openings and {cam['alarm_days_per_uy']:.2f} alarm days per unit-year (alarm-day share {cam['alarm_day_share']:.5f}); Cambron 2018 states no false-alarm target",
    )
    rows, per = [], []
    for me, (d, a, _src) in design.items():
        g = pub[pub["method"] == me]
        if me == "ali_peer_index":
            g = g[g["fleet"] != "kelmarsh"]
        for _, r in g.iterrows():
            fc = r["fbm"]
            line = d * np.cumsum(r["uybm"])
            cum = np.cumsum(fc)
            per.append({"method": me, "fleet": r["fleet"], "false_exempt_per_uy": r["n_false_exempt"] / r["uy"],
                        "false_raw_per_uy": r["n_false"] / r["uy"], "design_per_uy": d,
                        "x_design_exempt": r["n_false_exempt"] / r["uy"] / d, "x_design_raw_cum_final": cum[-1] / max(line[-1], 1e-9),
                        "months_above_design_line": float((cum > line).mean()), "far_day": r["far_day"], "alpha_day": a,
                        "x_alpha_day": r["far_day"] / a if a else np.nan})  # fmt: skip
        gg = pd.DataFrame([p for p in per if p["method"] == me])
        pooled_ex = g["n_false_exempt"].sum() / (d * g["uy"].sum())
        pooled_raw = g["n_false"].sum() / (d * g["uy"].sum())
        pooled_day = (g["far_day"] * g["n_normal"]).sum() / g["n_normal"].sum()
        # old figure: final cumulative false / (0.5 x t), raw false, core-7 mean (what bench.md quoted)
        rows.append({
            "method": me, "paper": PAPER[me], "design per uy": d, "fleets": len(g), "false/uy exempt (pooled)": g["n_false_exempt"].sum() / g["uy"].sum(),
            "x design, exempt, pooled": pooled_ex, "x design, raw, pooled": pooled_raw,
            "x design per fleet (min-max, exempt)": f"{gg['x_design_exempt'].min():.2f}-{gg['x_design_exempt'].max():.2f}",
            "x design, cum. raw, mean of fleets": gg["x_design_raw_cum_final"].mean(),
            "alarm-day share (pooled)": pooled_day, "x per-test level": (pooled_day / a) if a else np.nan,
            "OLD x eps-line (eps 0.5, raw cum., core 7 mean)": old_cum.get(me, np.nan),
        })  # fmt: skip
    t = pd.DataFrame(rows)
    pf = pd.DataFrame(per)
    L = ["## 15. F2: each published competitor scored against ITS OWN design rate\n"]
    L.append(
        "Published operating points only (one row per competitor and fleet; they do not depend on our eps). Design rates converted to false alarms per unit-year, with the source of each conversion:\n"
    )
    for me, (d, _a, src) in design.items():
        L.append(f"- `{me}`: {d:.4g} per unit-year. {src}.")
    L.append("")
    L.append("Not applicable (reported, never dropped):\n")
    for me, why in NOT_APPLICABLE.items():
        if me in ("cambron_ewma",):
            continue
        L.append(f"- `{me}`: {why}.")
    L.append(
        "- `ali_peer_index` on Kelmarsh: needs >= 6 peers, the fleet has 6 units (5 peers): never alarms; the fleet is left out of its row."
    )
    L.append("")
    L.append(
        "`x design` = realised false openings per unit-year / design rate. `exempt` drops unlabelled status-log stops, `raw` counts every opening outside a labelled episode (both are upper bounds: unlabelled real events stay in the count; see section 17). "
        "`alarm-day share / per-test level` compares the day-level false-alarm share (Xu's FAR) with the per-test level for the three designs stated per test (Papatheou, Ali, Leloux): it is the like-for-like quantity because an opening merges consecutive alarm days. "
        "`OLD` is the figure quoted before (final cumulative raw false openings over the eps x t line at OUR eps = 0.5, mean over the 7 core fleets), recomputed here from the stored `false_by_month` and identical to the old table.\n"
    )
    L.append(
        md(
            t,
            {
                "design per uy": ".4g",
                "false/uy exempt (pooled)": ".3f",
                "x design, exempt, pooled": ".2f",
                "x design, raw, pooled": ".2f",
                "x design, cum. raw, mean of fleets": ".2f",
                "alarm-day share (pooled)": ".4f",
                "x per-test level": ".2f",
                "OLD x eps-line (eps 0.5, raw cum., core 7 mean)": ".2f",
            },
        )
        + "\n"
    )
    return {"fixes_f2_design": t, "fixes_f2_cells": pf}, L, t, cam


# ── F3 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def f3_tables(results: dict) -> tuple[dict, list[str], pd.DataFrame]:
    mk, run = latest("jam_mask_fix")
    df = pd.DataFrame(mk["rows"])
    df["tot/eps"] = df["total_rate"] / df["eps"]
    df["h_pt/eps"] = df["h_pt"] / df["eps"]
    df["h_open/eps"] = df["h_open"] / df["eps"]
    g = df.groupby(["eps", "method"])
    t = g.agg(**{"total/eps": ("tot/eps", "mean"), "recall persistent": ("recall_persist", "mean"), "recall sd": ("recall_persist", "std"),
                 "share fault days alarmed": ("share_days_alarm", "mean"), "share sd": ("share_days_alarm", "std"),
                 "h_pt/eps": ("h_pt/eps", "mean"), "h_open/eps": ("h_open/eps", "mean")}).reset_index()  # fmt: skip
    order = [
        "aci_orig",
        "pid_orig",
        "aci_ren",
        "pid_ren",
        "aci_n1",
        "pid_n1",
        "ticket_controller",
        "open_hist",
        "open_ren",
    ]
    t["method"] = pd.Categorical(t["method"], order)
    t = t.sort_values(["eps", "method"])
    L = [
        "## 16. F3: masking, re-run with the point-level loops not starved (post-hoc correction; pre-stated in `bench_fixes.md`)\n"
    ]
    L.append(
        f"`jam_mask_fix` (`{run.parent.name}/{run.name}`; PVDAQ 7333 with 8 ramps + 8 steps injected, 20 seeds, {mk['n_units']} units, {mk['unit_years']:.0f} unit-years). "
        "`*_orig` = the jam configuration (point-level target r_star, n = 2); `*_ren` = target `alpha_of(eps, 2, 7)` (ours: the renewal level); `*_n1` = n = 1; "
        "`ticket_controller` nominal; `open_hist` = open loop with the history-calibrated cut (clipped at k_max = 8 for eps <= 0.5: no calibration happened there); "
        "`open_ren` = open loop at the renewal cut, null-calibrated (its realised rate is far above eps: masking and alarm volume are not separable for this row). "
        "`share fault days alarmed` = share of labelled persistent-fault unit-days under an open alarm (the masking measure; recall falls for a different reason at large eps, "
        "because tickets are already open when the fault starts). `h_pt / eps` = persistent-fault unit-days per unit-year over eps (the load a point-level loop sees); "
        "`h_open / eps` = persistent episodes per unit-year over eps (the load an event-count loop sees).\n"
    )
    L.append(
        md(
            t,
            {
                "total/eps": ".2f",
                "recall persistent": ".3f",
                "recall sd": ".3f",
                "share fault days alarmed": ".3f",
                "share sd": ".3f",
                "h_pt/eps": ".1f",
                "h_open/eps": ".3f",
            },
        )
        + "\n"
    )
    # real-fleet load
    rl = []
    for fl in CORE:
        r = results[fl]
        h = r["n_episodes"] / r["unit_years"]
        rl.append(
            {"fleet": LABEL[fl], "labelled episodes per unit-year (h)": h, **{f"h/eps at eps={e}": h / e for e in EPS}}
        )
    rl = pd.DataFrame(rl)
    L.append(
        "Fault load h of the real fleets (labelled episodes per unit-year; every episode is an event an event-count loop must open; the opening budget eps is shared with them):\n"
    )
    L.append(md(rl, {"labelled episodes per unit-year (h)": ".2f", **{f"h/eps at eps={e}": ".2f" for e in EPS}}) + "\n")
    return {"fixes_f3_masking": t, "fixes_f3_real_load": rl}, L, t


# ── helpers on matched / validity matrices ──────────────────────────────────────────────────────────────────
def pooled_matrices(R: pd.DataFrame, groups: list[list[str]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(matched recall eps .5, validity score, match ok) per group of pooled fleets; rows = group names."""
    nom = nominal(R)
    mat = R[(R["mode"] == "matched") & (R["eps"] == 0.5)]
    rec, val, okm = {}, {}, {}
    for grp in groups:
        name = "+".join(grp)
        m = mat[mat["fleet"].isin(grp)]
        a = m.groupby("method").agg(det=("n_det", "sum"), ep=("n_ep", "sum"), ok=("ok", "all"))
        rec[name] = a["det"] / a["ep"]
        okm[name] = a["ok"].astype(bool)
        n = nom[nom["fleet"].isin(grp)]
        sc = {}
        for me, g in n.groupby("method"):
            cells, logs = 0, []
            for e in EPS:
                ge = g[g["eps"] == e]
                nf, uy = ge["n_false_exempt"].sum(), ge["uy"].sum()
                ratio = nf / (e * uy)
                cells += int(BAND[0] <= ratio <= BAND[1])
                logs.append(abs(math.log((nf + 0.5) / (e * uy))))
            sc[me] = -(cells - float(np.median(logs)) / 1e3)  # higher better: cells first, ties by median abs log
        val[name] = pd.Series(sc)
    return pd.DataFrame(rec).T, pd.DataFrame(val).T, pd.DataFrame(okm).T


def cannot_alarm(R: pd.DataFrame) -> list[str]:
    n = R[(R["fleet"].isin(CORE)) & (R["mode"].isin(["nominal", "published"])) & ((R["eps"] == 0.5) | R["eps"].isna())]
    z = n.assign(zero=n["n_open"] == 0).groupby("method")["zero"].sum()
    return sorted(z[z >= 5].index)


# ── S1 / S3 ──────────────────────────────────────────────────────────────────────────────────────────────────
def s1_s3_tables(
    R: pd.DataFrame, results: dict, tier: dict[str, str], eps_ep: dict[str, pd.DataFrame]
) -> tuple[dict, list[str]]:
    dead = cannot_alarm(R)
    scopes = {"core 7": [[f] for f in CORE], "core, HoT 2016-19 and 2020-24 merged (6 blocks)": [["hot_ho", "hot_design"], ["penmanshiel"], ["kelmarsh"], ["2107"], ["7333"], ["9068"]],
              "core without HoT 2016-19 (6)": [[f] for f in CORE if f != "hot_ho"], "core without HoT 2020-24 (6)": [[f] for f in CORE if f != "hot_design"],
              "wind, 4 fleets": [[f] for f in WIND], "wind, HoT merged (3 blocks)": [["hot_ho", "hot_design"], ["penmanshiel"], ["kelmarsh"]],
              "PV, 3 fleets (labels derived from the production signal)": [[f] for f in PV]}  # fmt: skip
    fr_rows, rank_rows = [], []
    for sc, groups in scopes.items():
        rec, val, okm = pooled_matrices(R, groups)
        for metric, mat in (("recall at matched rate", rec), ("rate validity (ours)", val)):
            cols = [c for c in mat.columns if c not in dead and not mat[c].isna().any()]
            v = mat[cols]
            if v.shape[0] < 3:
                continue
            f = bs.friedman(v, True)
            mr = pd.Series(f["mean_ranks"]).sort_values()
            fr_rows.append({"scope": sc, "metric": metric, "blocks": f["n_fleets"], "methods (cannot-alarm dropped)": f["k_methods"], "chi2": f["chi2"], "p": f["p_chi2"], "Nemenyi CD": f["cd"],
                            "top 3 (mean rank)": "; ".join(f"{k} {x:.1f}" for k, x in mr.head(3).items()),
                            "best Tier A/B (mean rank)": "; ".join(f"{k} {x:.1f}" for k, x in mr[[k for k in mr.index if tier.get(k, "C") in ("A", "B")]].head(2).items())})  # fmt: skip
            if metric.startswith("recall"):
                for k, x in mr.items():
                    rank_rows.append(
                        {
                            "scope": sc,
                            "method": k,
                            "tier": tier.get(k, "C"),
                            "mean rank": x,
                            "match not ok in blocks": int((~okm[k]).sum()) if k in okm else np.nan,
                        }
                    )
    fr = pd.DataFrame(fr_rows)
    rk = pd.DataFrame(rank_rows)
    L = ["## 17. S1 and S3: domain split, Friedman sensitivity, Holm-corrected paired comparisons\n"]
    L.append(
        f"Methods that cannot alarm (zero openings on at least 5 of the 7 core fleets at eps = 0.5 / published): **{', '.join(dead)}**; they are removed from every Friedman / Nemenyi analysis below. "
        "The two HoT fleets are the same 21 turbines in different years: merged = episodes and exposure pooled. All statements are a **descriptive ranking**, not a significance claim about a best method; "
        "Tier C rows (ours and mechanism references) are never called 'the best baseline'.\n"
    )
    L.append(
        "**S1 split.** Wind labels come from independent status / fault logs (HoT, Penmanshiel, Kelmarsh). PV labels (2107, 7333, 9068) are derived from the production signal itself "
        "(unit below 1 % of the peer median, or missing, while the fleet produces): **near-circular for peer-comparison rules**, whose alarm condition is nearly the labelling rule (Ali's silent-day rule is the NaN clause). "
        "The PV recall ranking is therefore reported separately and must not carry a claim about which method detects real faults.\n"
    )
    L.append(md(fr, {"chi2": ".1f", "p": ".1e", "Nemenyi CD": ".1f"}) + "\n")
    out = {"fixes_s3_friedman": fr, "fixes_s1_ranks": rk}
    for sc in ("wind, HoT merged (3 blocks)", "PV, 3 fleets (labels derived from the production signal)", "core 7"):
        s = rk[rk["scope"] == sc].sort_values("mean rank").head(8)
        L.append(
            f"Top 8 by matched recall, {sc} (mean rank, lower is better; Tier column; `match not ok` = blocks where the matched opening count is outside [0.8, 1.25] x target):\n"
        )
        L.append(md(s[["method", "tier", "mean rank", "match not ok in blocks"]], {"mean rank": ".1f"}) + "\n")
    # Holm paired
    reps = list(REPS.values())
    tests, tl = holm_tests(R, eps_ep, reps)
    out["fixes_s3_holm"] = tests
    L.append(tl)
    return out, L, fr, rk, dead


def holm_tests(
    R: pd.DataFrame, eps_ep: dict[str, pd.DataFrame], reps: list[str], B: int = 10000, seed: int = 0
) -> tuple[pd.DataFrame, str]:
    mat = R[(R["mode"] == "matched") & (R["eps"] == 0.5)]
    rows = []
    for dom, fleets in (("wind (4 fleets, independent labels)", WIND), ("PV (3 fleets, near-circular labels)", PV)):
        units, fl_id = [], []
        D = {m: [] for m in reps}
        for fl in fleets:
            ep = eps_ep[fl]
            for m in reps:
                r = mat[(mat["fleet"] == fl) & (mat["method"] == m)]
                D[m].extend(1.0 * (np.asarray(r.iloc[0]["ttd"]) >= 0))
            units.extend(ep["unit"].tolist())
            fl_id.extend([fl] * len(ep))
        M = np.column_stack([D[m] for m in reps])
        units, fl_id = np.asarray(units), np.asarray(fl_id)
        blocks = {
            fl: {u: np.flatnonzero((fl_id == fl) & (units == u)) for u in np.unique(units[fl_id == fl])}
            for fl in fleets
        }
        rng = np.random.default_rng(seed)
        boot = np.empty((B, len(reps)))
        for b in range(B):
            idx = []
            for fl in fleets:
                us = list(blocks[fl])
                pick = rng.choice(len(us), size=len(us), replace=True)
                idx.extend(blocks[fl][us[i]] for i in pick)
            boot[b] = M[np.concatenate(idx)].mean(axis=0)
        mean = M.mean(axis=0)
        pairs = []
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                d = boot[:, i] - boot[:, j]
                p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                p = min(1.0, max(p, 1.0 / B))
                pairs.append(
                    {
                        "domain": dom,
                        "a": reps[i],
                        "b": reps[j],
                        "recall a": mean[i],
                        "recall b": mean[j],
                        "diff": mean[i] - mean[j],
                        "ci_lo": float(np.percentile(d + (mean[i] - mean[j]) - d.mean(), 2.5)),
                        "ci_hi": float(np.percentile(d + (mean[i] - mean[j]) - d.mean(), 97.5)),
                        "p": p,
                    }
                )
        pr = pd.DataFrame(pairs).sort_values("p").reset_index(drop=True)
        m = len(pr)
        holm = np.maximum.accumulate([min(1.0, (m - k) * p) for k, p in enumerate(pr["p"])])
        pr["p Holm"] = holm
        rows.append(pr)
    t = pd.concat(rows, ignore_index=True)
    L = [
        "**Holm-corrected paired comparisons** between one pre-declared representative per method class (the Tier A competitor ranked first in the class by `baselines.md`, ours = the pre-registered primary config; "
        "declared in `experiments/bench_fixes.py` `REPS` before the tests were computed, after the ranks of `bench.md` had been read, by a rule that does not use them): "
        + "; ".join(f"{k}: `{v}`" for k, v in REPS.items())
        + ". Matched recall at eps = 0.5, episodes pooled over the domain's fleets, units resampled within fleet (10000 draws, seed 0), two-sided bootstrap p, Holm over the 28 pairs per domain. "
        "`ali_peer_index` cells that are not rate-matched are included as they are (flagged in the ranking tables).\n"
    ]
    for dom in t["domain"].unique():
        s = t[t["domain"] == dom]
        L.append(
            f"{dom}: {int((s['p Holm'] < 0.05).sum())} of {len(s)} pairs significant after Holm (alpha 0.05). Pairs with the smallest p:\n"
        )
        L.append(
            md(
                s.head(8)[["a", "b", "recall a", "recall b", "diff", "ci_lo", "ci_hi", "p", "p Holm"]],
                {
                    "recall a": ".3f",
                    "recall b": ".3f",
                    "diff": "+.3f",
                    "ci_lo": "+.3f",
                    "ci_hi": "+.3f",
                    "p": ".4f",
                    "p Holm": ".4f",
                },
            )
            + "\n"
        )
    return t, "\n".join(L)


# ── S2 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def s2_tables(R: pd.DataFrame, fold: dict, results: dict) -> tuple[dict, list[str], pd.DataFrame]:
    rows = []
    for f in fold["fleets"]:
        rows.append({"fleet": f["fleet"], "unit_years": f["unit_years"], **{f"K={k} observed": f["floor"][k] for k in ("2", "3", "4")},
                     "K=3 chance null": f["floor_null"]["3"], "K=3 null sd": f["floor_null_sd"]["3"],
                     "K=3 excess over chance": f["floor"]["3"] - f["floor_null"]["3"], "K=4 excess over chance": f["floor"]["4"] - f["floor_null"]["4"]})  # fmt: skip
    t = pd.DataFrame(rows)
    nom = nominal(R[R["fleet"].isin(CORE)])
    cell = nom.copy()
    cell["ratio"] = cell["n_false_exempt"] / (cell["eps"] * cell["uy"])
    lines = []
    for _, r in t[t["fleet"].isin(CORE)].iterrows():
        for e in EPS:
            if r["K=3 excess over chance"] > BAND[1] * e:
                g = cell[(cell["fleet"] == r["fleet"]) & (cell["eps"] == e)]
                inb = g[(g["ratio"] >= BAND[0]) & (g["ratio"] <= BAND[1])]
                rec5 = nom[(nom["fleet"] == r["fleet"]) & (nom["eps"] == 0.5)].set_index("method")["recall"]
                lines.append({"fleet": LABEL[r["fleet"]], "eps": e, "floor (K=3 excess, per uy)": r["K=3 excess over chance"], "1.2 x eps": BAND[1] * e, "methods in band": len(inb),
                              "of which near-blind (recall < 0.05)": int((rec5.reindex(inb["method"]).fillna(0) < 0.05).sum()),
                              "in band, not near-blind": ", ".join(sorted(m for m in inb["method"] if rec5.get(m, 0) >= 0.05)) or "-"})  # fmt: skip
    cells = pd.DataFrame(lines)
    L = ["## 18. S2: label-free floor of unlabelled events, and cells the labels cannot resolve\n"]
    L.append(
        "**Floor (ours, an estimate, not a field measure).** Eight detectors of different families at their nominal calibration (`rule_xy`, `peers_leloux`, `daily_z`, `cambron_ewma`, `papatheou_evs`, `cosmo_pub`, `leloux_pub`, `ticket_controller`) "
        "mark their false, non-exempt openings (outside every labelled episode) on a +-3 day band; a cluster of days covered by at least K different detectors is an event several detectors agree on that no label covers. "
        "`floor` = clusters per unit-year. The chance null rolls every detector's coverage of every unit by an independent random shift (20 permutations), keeping each detector's own rate and clustering: "
        "the null was added after the first run showed K = 3 floors on 7333 that looked inflated by coincidences (first run kept in `results/bench_fixfold/`). The detectors share one peer-residual construction, so agreement is not independent evidence; "
        "it also counts data artefacts, not only physical events. Run `bench_fixfold` (`bench_fixfold/20261022T122836Z-0147c58`).\n"
    )
    L.append(md(t, {"unit_years": ".0f", **{c: ".3f" for c in t.columns if c.startswith("K=")}}) + "\n")
    L.append(
        "**Cells the labels cannot resolve (ours):** the K = 3 excess floor exceeds 1.2 x eps, so a detector that sees the events several others agree on cannot land in the band or below the 1.2 eps ceiling; it can pass only by missing them. Methods in band in those cells:\n"
    )
    L.append(md(cells, {"floor (K=3 excess, per uy)": ".2f", "1.2 x eps": ".2f"}) + "\n")
    return {"fixes_s2_floor": t, "fixes_s2_cells": cells}, L, t


# ── S4 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def s4_tables(R: pd.DataFrame, fold: dict) -> tuple[dict, list[str]]:
    pub = R[(R["mode"] == "published") & R["fleet"].isin(CORE)]
    rows = []
    sens = {}
    for f in fold["fleets"]:
        for s in f["sens"]:
            sens.setdefault(s["name"], []).append((f["fleet"], s))
    for name, lst in sens.items():
        parent = lst[0][1]["parent"]
        keep = [(fl, s) for fl, s in lst if fl in CORE and not (parent == "ali_peer_index" and fl == "kelmarsh")]
        p = pub[(pub["method"] == parent) & pub["fleet"].isin([k[0] for k in keep])]
        uy = sum(s["unit_years"] for _, s in keep)
        nf = sum(s["n_false_exempt"] for _, s in keep)
        nn = sum(s["n_normal"] for _, s in keep)
        far = sum(s["far_day"] * s["n_normal"] for _, s in keep) / nn
        rec = float(np.mean([s["recall"] for _, s in keep]))
        d = DESIGN.get(parent)
        rows.append({"competitor": parent, "variant": name, "deviation varied": lst[0][1]["deviation"], "fleets": len(keep),
                     "published row: false/uy exempt": p["n_false_exempt"].sum() / p["uy"].sum(), "variant: false/uy exempt": nf / uy,
                     "published row: recall": p["recall"].mean(), "variant: recall": rec,
                     "published row: alarm-day share": (p["far_day"] * p["n_normal"]).sum() / p["n_normal"].sum(), "variant: alarm-day share": far,
                     "design per uy": d[0] if d else np.nan, "variant x design": nf / uy / d[0] if d else np.nan})  # fmt: skip
    t = pd.DataFrame(rows)
    listed = pd.DataFrame(
        [
            (
                "skomedal",
                "k chosen on in-sample synthetic steps; one Phase-I refinement pass; budget replay instead of the 10-year rule (DEV-1..5)",
                "most rate-moving: replacing the 10-year rule by the budget replay; needs a re-implementation of the rule's brute force (not cheap)",
            ),
            (
                "leloux",
                "peer = group median instead of correlation-weighted neighbours within 10 km; sigma from a causal history, not the year's right half",
                "needs neighbour correlations that no benchmark fleet has (no geography): not run",
            ),
            (
                "cosmo_pub",
                "Gaussian robust z instead of the uniform conformal z; same-day pool instead of a week of daily models",
                "needs the conformal z of the paper; not cheap, not run",
            ),
            (
                "cambron_ewma",
                "signal is the daily yield ratio, not a generator-temperature difference; one-sided; > 25 turbines assumed",
                "the temperature channel does not exist in the daily data; fleets of 6-21 turbines are below the paper's own > 25 minimum (listed, not varied)",
            ),
            (
                "papatheou_evs",
                "regression on the mean of the others instead of a power-curve model",
                "no power curve in daily data: not run (the block length is varied above)",
            ),
            (
                "ali_peer_index",
                "no clear-sky normalisation (csd = 1); history-only threshold; >= 6 peers",
                "clear-sky data not in the benchmark frames (not run); the threshold is varied above",
            ),
            (
                "rule_xy",
                "peer median replaces the physical expectation; low-energy gate instead of the cloudy-day filter",
                "no physical model: not run",
            ),
            (
                "zhao2019",
                "one peer group for the whole fleet; one LAI per window; daily instead of 1-min",
                "resolution cannot be raised on daily data: not run",
            ),
            ("sign_test", "daily aggregates instead of 5-min", "cannot be varied without sub-daily data: not run"),
            (
                "farouq",
                "scalar NCM, one-sided, plug-in peer group, daily data",
                "needs sub-daily data for the published calibration: not run",
            ),
        ],
        columns=["competitor", "deviation (from the competitor's docstring / baselines.md)", "why no sensitivity row"],
    )
    L = ["## 19. S4: port fidelity, one sensitivity row per Tier A competitor where it is cheap\n"]
    L.append(
        "Every Tier A row is an approximate port (`research/baselines.md` 1.1). Below, the deviation judged most likely to move the competitor's own rate was varied using existing arguments (`bench_fixfold`, same scorer, published operating point, core 7 fleets). The variants are fidelity checks, not tuning, and nothing was selected on their outcome.\n"
    )
    L.append(
        md(
            t,
            {c: ".3f" for c in t.columns if c.startswith(("published", "variant", "design"))}
            | {"variant x design": ".2f"},
        )
        + "\n"
    )
    L.append("Deviations not varied (listed, with the reason):\n")
    L.append(md(listed) + "\n")
    return {"fixes_s4_sens": t}, L


# ── S6 ───────────────────────────────────────────────────────────────────────────────────────────────────────
def s6_tables() -> tuple[dict, list[str]]:
    adt = pd.read_csv(RES / "bench" / "adt.csv").set_index("m")
    cols = ["1.0", "2.0", "5.0", "10.0", "50.0"]
    pick = [
        "amr_fast (matched)",
        "amr_sb (matched)",
        "fm_frozen (matched)",
        "ticket_controller (matched)",
        "skomedal (matched)",
        "skomedal_pub (published)",
        "cosmo_pub (published)",
        "leloux (matched)",
    ]
    a = adt.loc[pick, cols + ["FN (all delta)"]].reset_index()
    ali = {fl: pd.read_csv(RES / "bench" / f"ali_{fl}.csv") for fl in ("2107", "9069")}
    rows = []
    for fl, g in ali.items():
        g = g.sort_values("AP_ub", ascending=False).reset_index(drop=True)
        am = g[g["method"].str.contains("amr_fast")].iloc[0]
        al = g[g["method"] == "Ali peer index, unmasked"].iloc[0]
        rows.append({"fleet": fl, "first on AP": g.iloc[0]["method"], "amr_fast AP": am["AP_ub"], "Ali unmasked AP": al["AP_ub"], "amr_fast day precision": am["precision_ub"], "Ali unmasked day precision": al["precision_ub"],
                     "amr_fast event recall": am["event_recall"], "Ali unmasked event recall": al["event_recall"]})  # fmt: skip
    t = pd.DataFrame(rows)
    L = ["## 20. S6: counter-findings that favour adaptation (stored numbers, not re-run)\n"]
    L.append(
        "Mean days to the first alarm after a step of delta x MAD on PVDAQ 9069 (Skomedal's protocol on an open fleet; not a reproduction), matched rate or published point; the adaptive rules absorb the new level in 7-16 % of strings (FN column):\n"
    )
    L.append(md(a, {c: ".1f" for c in cols} | {"FN (all delta)": ".2f"}) + "\n")
    L.append("Ali protocol (not a reproduction; the 99th-percentile threshold is in-sample on unperturbed days):\n")
    L.append(md(t, {c: ".3f" for c in t.columns if c != "fleet" and c != "first on AP"}) + "\n")
    L.append(
        "Also stored: `jpv.md` J2, ramp + long recall of the fleet monitor against the matched raw-z loop (`rawz_basic`): +0.230 [+0.151, +0.316] at B = 5; against `v1_od7w` the same table gives 0.880 for `v1_od7w` and 0.864 for ours (no gain over that loop).\n"
    )
    return {"fixes_s6_adt": a, "fixes_s6_ali": t}, L


# ── S7 / S8 ──────────────────────────────────────────────────────────────────────────────────────────────────
def s7_table(R: pd.DataFrame, tier: dict[str, str]) -> tuple[dict, list[str]]:
    names = sorted(set(R[R["mode"].isin(["nominal", "published"])]["method"]))
    rows = []
    for m in names:
        if m in PAPER:
            kind = "published competitor (Tier A, approximate port)"
        elif m in POSITIONING:
            kind = "published, positioning (author's own safeband, Tier B)"
        elif m in PUBLISHED_MECHANISM:
            kind = "published mechanism reference (Tier C, not a fleet-problem competitor)"
        else:
            kind = "ours: variant, near-duplicate or mechanism baseline"
        rows.append({"method": m, "kind": kind, "paper": PAPER.get(m, "-")})
    t = pd.DataFrame(rows)
    papers = sorted(set(t[t["kind"].str.startswith("published competitor")]["paper"]))
    cnt = t.groupby("kind").size()
    L = ["## 21. S7: what the 36 rows are\n"]
    L.append(
        f"Distinct published competitors: **{len(papers)}** ({', '.join(papers)}), run as {int(cnt.get('published competitor (Tier A, approximate port)', 0))} rows (several calibrations per paper). "
        "Plus 2 rows of the author's own safeband (positioning) and 5 published alarm-count controllers kept as mechanism references. The remaining "
        f"{int(cnt.get('ours: variant, near-duplicate or mechanism baseline', 0))} rows are our variants, baselines and near-duplicates (for example `leloux_pub` / `leloux_gauss` / `peers_leloux`, `fm_*`, `amr_*`, `stack_fast`). "
        "LEAD is a buildings data set (human point labels, every method below 3 % recall), not a PV or wind fleet; it enters only the `all 10` sensitivity. Every competitor is an approximate port with its deviations listed (section 19).\n"
    )
    L.append(md(t) + "\n")
    return {"fixes_s7_kinds": t}, L


def s8_table(R: pd.DataFrame, eps_ep: dict[str, pd.DataFrame]) -> tuple[dict, list[str]]:
    mat = R[(R["mode"] == "matched") & (R["eps"] == 0.5) & R["fleet"].isin(CORE)]
    reps = [
        "leloux",
        "ali_peer_index",
        "papatheou_evs",
        "cambron_ewma",
        "ticket_controller",
        "peers_leloux",
        "rule_xy",
        "fm_frozen",
        "amr_fast",
        "amr_sb",
    ]
    bins = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 13), (14, 10_000)]
    rows = []
    for m in reps:
        det, dur = [], []
        for fl in CORE:
            ep = eps_ep[fl]
            r = mat[(mat["fleet"] == fl) & (mat["method"] == m)]
            if r.empty:
                continue
            det.extend(np.asarray(r.iloc[0]["ttd"]) >= 0)
            dur.extend(ep["dur"].tolist())
        det, dur = np.asarray(det), np.asarray(dur)
        row = {"method": m, "on-delay n": ONDELAY.get(m, "-")}
        for lo, hi in bins:
            s = (dur >= lo) & (dur <= hi)
            lab = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10_000 else f">={lo}")
            row[f"{lab} d (n={int(s.sum())})"] = float(det[s].mean()) if s.any() else np.nan
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("on-delay n", key=lambda s: pd.to_numeric(s, errors="coerce"))
    L = ["## 22. S8: duration against on-delay\n"]
    L.append(
        "Pooled core-7 recall by episode length in days at the matched rate (eps = 0.5), per method with its on-delay n (code-verified; `rule_xy`: 3 d for the 60 % rule, 7 d for the 80 % rule). "
        "An n-run rule cannot open on an episode shorter than n days, so its recall on those lengths is near zero by construction and the 'duration' effect for it is the on-delay; "
        "for instant rules (n = 1) the same decline with length is not an on-delay effect. Episodes of 7 days and longer are not binding for any n <= 5. "
        "The claim is therefore worded as 'recall falls with episode length relative to the method's on-delay n', and the label type confounds it (PV episodes are 1-day heavy; wind has none).\n"
    )
    L.append(md(t, {c: ".2f" for c in t.columns if " d (n=" in c}) + "\n")
    return {"fixes_s8_duration": t}, L


# ── build ────────────────────────────────────────────────────────────────────────────────────────────────────
def build(results: dict[str, dict]) -> tuple[dict[str, pd.DataFrame], list[str], dict]:
    R = frame(results)
    tier = bs.tiers()
    fold, fold_run = latest("bench_fixfold")
    eps_ep = {}
    for f in fold["fleets"]:
        ep = pd.DataFrame(f["episodes"], columns=["unit", "onset", "end"])
        ep["dur"] = (pd.to_datetime(ep["end"]) - pd.to_datetime(ep["onset"])).dt.days + 1
        eps_ep[f["fleet"]] = ep
    out: dict[str, pd.DataFrame] = {}
    L: list[str] = []
    o, ls, ceil, meth = f1_tables(R, results, tier)
    out |= o
    L += ls
    # old figure: eps 0.5, raw cumulative curve final ratio, mean over core 7
    pub = R[(R["mode"] == "published") & R["fleet"].isin(CORE)]
    old = {}
    for me, g in pub.groupby("method"):
        old[me] = float(
            np.mean([np.cumsum(r["fbm"])[-1] / max(0.5 * np.cumsum(r["uybm"])[-1], 1e-9) for _, r in g.iterrows()])
        )
    o, ls, f2, cam = f2_tables(R, results, old)
    out |= o
    L += ls
    o, ls, f3 = f3_tables(results)
    out |= o
    L += ls
    o, ls, fr, rk, dead = s1_s3_tables(R, results, tier, eps_ep)
    out |= o
    L += ls
    o, ls, floor = s2_tables(R, fold, results)
    out |= o
    L += ls
    o, ls = s4_tables(R, fold)
    out |= o
    L += ls
    o, ls = s6_tables()
    out |= o
    L += ls
    o, ls = s7_table(R, tier)
    out |= o
    L += ls
    o, ls = s8_table(R, eps_ep)
    out |= o
    L += ls
    L.append(f"Fold-level run: `bench_fixfold/{fold_run.name}`; masking run: `jam_mask_fix` (section 16).\n")
    info = {"ceil": ceil, "f2": f2, "dead": dead, "fr": fr, "floor": floor, "f1_methods": meth, "f3": f3, "cam": cam}
    return out, L, info


if __name__ == "__main__":
    res = {fl: bs.load_run(fl)[0] for fl in ALL}
    out, L, info = build(res)
    print("\n".join(L))
    _ = json
