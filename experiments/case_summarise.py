# type: ignore
"""Summarise the SolarEdge case study: results/case/*.csv and results/case/figures/*.pdf (figures read the CSVs / result
files only, never the data).

Run: uv run python experiments/case_summarise.py   (the latest clean run of case_main and of case_inject)

- summary.csv: one row per (method, epsilon): rate, operator load, fleet-wide share, string concentration;
- story.csv: module 1.6.7 per method (first alarm, ticket lengths, rank, tickets);
- agreement_jaccard.csv, consensus.csv, top10.csv: overlap of the alarmed-module sets (epsilon = 0.5 / published level);
- inject_summary.csv: the injected-fault check (mean and sd over seeds), kept apart from the label-free results;
- figures: timeline_1_6_7.pdf, story_scores.pdf, rate_vs_eps.pdf, string_share.pdf, agreement.pdf (8.4 cm wide, vector).
"""

import gzip
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = Path("results")
OUT = RES / "case"
FIG = OUT / "figures"
WIDTH_IN = 8.4 / 2.54
BLUE, ORANGE, GREEN, VERMILION, GREY, SKY, PURPLE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#7F7F7F",
    "#56B4E9",
    "#CC79A7",
)
PRIMARY_EPS = 0.5
STORY_FIRST_FLAG = pd.Timestamp("2021-08-05")
MANUAL_SUSPICION = pd.Timestamp("2021-09-05")

mpl.rcParams.update(
    {
        "font.size": 6,
        "axes.labelsize": 6,
        "legend.fontsize": 5,
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "lines.linewidth": 0.7,
        "axes.linewidth": 0.5,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

LABEL = {
    "v2021": "2021 method",
    "revised": "revised estimator",
    "v2021_wk": "2021, weekly refit",
    "revised_wk": "revised, weekly refit",
    "v2021_insample": "2021, in-sample",
    "revised_insample": "revised, in-sample",
    "leloux_pub": "Leloux (0.3 %)",
    "leloux_gauss": "Leloux, Gaussian cut",
    "skomedal_pub": "Skomedal (10 y)",
    "skomedal_eps": "Skomedal (budget)",
    "cosmo": "COSMO",
    "cosmo_std": "COSMO, standardised",
    "farouq_730": "Farouq (730 d)",
    "farouq_exp": "Farouq (expanding)",
    "rule_xy": "rule_xy",
    "cambron_ewma": "Cambron (EWMA)",
    "papatheou_evs": "Papatheou (EVS)",
    "ali_peer_index": "Ali (peer index)",
    "cosmo_pub": "COSMO (1e-5)",
    "daily_z": "daily_z",
    "rolling_quantile": "rolling quantile (30)",
    "rolling_quantile_w90": "rolling quantile (90)",
    "amr_sb": "safeband + rule",
    "amr_fast": "fast + rule",
    "ticket_controller": "ticket controller",
    "aci": "ACI",
    "conformal_pid": "conformal PID",
    "shin_cfar": "Shin",
    "bridges_threshold": "Bridges",
    "martinez_gil": "Martinez Gil",
}


def _latest_clean(name: str) -> Path:
    runs = []
    for d in sorted(p for p in (RES / name).iterdir() if (p / "meta.json").is_file()):
        if not json.loads((d / "meta.json").read_text())["git_dirty"]:
            runs.append(d)
    if not runs:
        raise SystemExit(f"no clean run in results/{name}")
    return runs[-1]


def _load(run: Path) -> dict:
    gz = run / "result.json.gz"
    if gz.is_file():
        return json.loads(gzip.open(gz, "rt").read())
    return json.loads((run / "result.json").read_text())


def _key(row: dict) -> str:
    return row["method"] if row["eps"] is None else f"{row['method']}@{row['eps']:g}"


def summary_table(res: dict) -> pd.DataFrame:
    rows = []
    for r in res["rows"]:
        m = r["metrics"]
        rec = {
            "method": r["method"], "group": r["group"], "eps": r["eps"], "status": r["status"],
            "causal": r["causal"], "extension": r["extension"],
        }  # fmt: skip
        rec |= {k: v for k, v in m.items() if k not in ("story", "arrays")}
        ok = r["status"] == "ok"
        rec["rate_over_eps"] = (m["rate_per_unit_year"] / r["eps"]) if (r["eps"] and ok) else np.nan
        if not ok:  # a method that cannot run has no rate
            rec["rate_per_unit_year"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def story_table(res: dict) -> pd.DataFrame:
    rows = []
    for r in res["rows"]:
        s = r["metrics"]["story"]
        first = pd.Timestamp(s["first_open"]) if s["first_open"] else None
        rows.append(
            {
                "method": r["method"], "eps": r["eps"], "status": r["status"], "causal": r["causal"],
                "extension": r["extension"], "n_tickets": s["n_tickets"], "carried_in": s["carried_in"],
                "first_open": s["first_open"],
                "days_after_2021_flag": (first - STORY_FIRST_FLAG).days if first is not None else np.nan,
                "days_before_manual": (MANUAL_SUSPICION - first).days if first is not None else np.nan,
                "alarm_days": s["alarm_days"], "longest_ticket_days": s["longest_ticket_days"],
                "rank_alarm_days": s["rank_alarm_days"], "ties_alarm_days": s["ties_alarm_days"],
                "rank_openings": s["rank_openings"], "ties_openings": s["ties_openings"],
                "n_modules_alarmed": r["metrics"]["n_modules_alarmed"],
                "intervals": ";".join(f"{a}..{b}" for a, b in s["intervals"]),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def primary_rows(res: dict, causal_only: bool = True, extensions: bool = True) -> list[dict]:
    """One row per method at the primary epsilon (published-level methods once), n/a methods left out."""
    out = []
    for r in res["rows"]:
        if r["eps"] not in (None, PRIMARY_EPS) or r["status"] != "ok":
            continue
        if causal_only and not r["causal"]:
            continue
        if not extensions and r["extension"]:
            continue
        if r["metrics"]["n_modules_alarm_days"] == 0:
            continue
        out.append(r)
    return out


def agreement(res: dict, units: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Jaccard overlap of the alarmed-module sets (>= 1 alarm day in the window), overlap of the top-10 sets, the
    consensus table over the frozen methods and the top-10 table."""
    rows = primary_rows(res)
    days = {r["method"]: pd.Series(r["metrics"]["arrays"]["unit_days"], index=units) for r in rows}
    opens = {r["method"]: pd.Series(r["metrics"]["arrays"]["unit_open"], index=units) for r in rows}
    sets = {m: set(d.index[d > 0]) for m, d in days.items()}
    names = list(sets)
    jac = pd.DataFrame(
        [[len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for b in names] for a in names], index=names, columns=names
    )
    tops: dict[str, list[str]] = {}
    top = []
    for m in names:
        order = pd.DataFrame({"days": days[m], "open": opens[m]}).sort_index()
        order = order.sort_values(["days", "open"], ascending=False, kind="stable")
        order = order[order["days"] > 0].head(10)
        tops[m] = list(order.index)
        top.append({"method": m, "n_alarmed": len(sets[m]), "top10": " ".join(order.index)})
    overlap = pd.DataFrame(
        [[len(set(tops[a]) & set(tops[b])) for b in names] for a in names], index=names, columns=names
    )
    frozen = [m for m in names if not any(r["method"] == m and r["extension"] for r in rows)]
    cons = pd.DataFrame(
        {
            "alarmed_by": pd.Series({u: sum(u in sets[m] for m in frozen) for u in units}),
            "openings": pd.Series(np.sum([opens[m].to_numpy() for m in frozen], axis=0), index=units),
        }
    )
    cons["string"] = [u.rsplit(".", 1)[0] for u in cons.index]
    cons = cons.sort_values(["alarmed_by", "openings"], ascending=False, kind="stable")
    cons["n_methods"] = len(frozen)
    return jac, overlap, cons, pd.DataFrame(top)


def story_scores_table(res: dict) -> pd.DataFrame:
    """The story module's own detector (2021 / revised, fitted on the history or in-sample): days above its training
    threshold, first day above, first day the trailing 7-row mean of the score is above."""
    dates = pd.to_datetime(res["dates"])
    hist_end = pd.Timestamp(res["hist_end"])
    rows = []
    for key, v in res["story_scores"].items():
        sc = pd.Series(v["score"], index=dates)
        above = sc > v["threshold"]
        ma = sc.rolling(7, min_periods=7).mean()
        mon = dates >= hist_end
        first = dates[above.to_numpy()].min() if above.any() else None
        first_ma = dates[(ma > v["threshold"]).to_numpy()].min() if (ma > v["threshold"]).any() else None
        first_mon = dates[(above & mon).to_numpy()].min() if (above & mon).any() else None
        rows.append(
            {
                "detector": key, "fit_rows": v["fit_rows"], "threshold": v["threshold"],
                "days_above_all": int(above.sum()), "days_above_monitored": int((above & mon).sum()),
                "first_above": None if first is None else str(first.date()),
                "first_above_monitored": None if first_mon is None else str(first_mon.date()),
                "first_ma7_above": None if first_ma is None else str(first_ma.date()),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def story_relative(res: dict) -> pd.DataFrame:
    """Module 1.6.7's energy relative to its string's median module (days with string median >= 1.5 kWh), by month, and
    the first day the trailing 7-day median of that ratio is below 0.97 / 0.90 / 0.80."""
    dates = pd.to_datetime(res["dates"])
    rel = pd.Series(res["story_value"], index=dates) / pd.Series(res["story_string_median"], index=dates)
    sunny = pd.Series(res["story_string_median"], index=dates) >= 1.5
    r = rel.where(sunny)
    med7 = r.rolling(7, min_periods=4).median()
    rows = [
        {"stat": f"median_rel_{p}", "value": float(r[r.index.to_period("M") == p].median())}
        for p in sorted(set(r.index.to_period("M")))
    ]
    for thr in (0.97, 0.90, 0.80):
        hit = med7[med7 < thr]
        rows.append({"stat": f"first_ma7_below_{thr}", "value": str(hit.index.min().date()) if len(hit) else None})
    return pd.DataFrame(rows)


def inject_summary(res: dict) -> pd.DataFrame:
    df = pd.DataFrame([{**{k: r[k] for k in ("seed", "method", "eps", "status")}, **r["metrics"]} for r in res["rows"]])
    df["false_rate"] = df["n_false"] / df["unit_years"]
    df["total_rate"] = df["n_open"] / df["unit_years"]
    df["eps_key"] = df["eps"].fillna(-1.0)
    cols = ["false_rate", "total_rate", "recall", "precision", "f1", "ewr", "ttd_median", "far_day"]
    g = df.groupby(["method", "eps_key", "status"], dropna=False)
    mean, sd = g[cols].mean(), g[cols].std(ddof=1)
    out = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).join(g.size().rename("n_seeds")).reset_index()
    out["eps"] = out["eps_key"].where(out["eps_key"] > 0)
    return out.drop(columns="eps_key")


# ─── Figures ──────────────────────────────────────────────────────────────────

ORDER = [
    "v2021", "revised", "v2021_wk", "revised_wk", "leloux_pub", "cosmo", "cosmo_std", "daily_z", "rule_xy",
    "cambron_ewma", "papatheou_evs", "ali_peer_index", "cosmo_pub",
    "amr_sb", "amr_fast", "ticket_controller", "aci", "conformal_pid", "bridges_threshold",
]  # fmt: skip


def timeline(res: dict, story: pd.DataFrame, path: Path) -> None:
    dates = pd.to_datetime(res["dates"])
    resid = np.array([np.nan if v is None else v for v in res["story_residual"]], dtype=float)
    hist_end = pd.Timestamp(res["hist_end"])
    rows = {(r["method"]): r for r in res["rows"] if r["eps"] in (None, PRIMARY_EPS)}
    shown = [m for m in ORDER if m in rows and rows[m]["status"] == "ok"]
    shown.append("v2021_insample")
    fig, (ax0, ax) = plt.subplots(
        2, 1, figsize=(WIDTH_IN, 3.9), sharex=True, gridspec_kw={"height_ratios": [1.1, 4.2], "hspace": 0.06}
    )
    ax0.plot(dates, 100 * resid, color=BLUE, lw=0.6)
    ax0.axhline(0, color=GREY, lw=0.3)
    ax0.set_ylabel("1.6.7 vs peers (%)")
    for a in (ax0, ax):
        a.axvspan(dates[0], hist_end, color=GREY, alpha=0.12, lw=0)
        a.axvline(STORY_FIRST_FLAG, color=VERMILION, lw=0.5, ls="--")
        a.axvline(MANUAL_SUSPICION, color=GREEN, lw=0.5, ls="--")
    ax0.text(
        STORY_FIRST_FLAG, ax0.get_ylim()[1], "2021 study\n5 Aug", color=VERMILION, fontsize=4.5, ha="right", va="top"
    )
    ax0.text(MANUAL_SUSPICION, ax0.get_ylim()[1], " manual\n ~5 Sep", color=GREEN, fontsize=4.5, ha="left", va="top")
    for i, m in enumerate(shown):
        r = rows[m]
        y = len(shown) - 1 - i
        iv = r["metrics"]["story"]["intervals"]
        col = GREY if not r["causal"] else (SKY if r["extension"] else BLUE)
        for a, b in iv:
            x0, x1 = mdates.date2num(pd.Timestamp(a)), mdates.date2num(pd.Timestamp(b)) + 1
            ax.broken_barh([(x0, x1 - x0)], (y - 0.35, 0.7), facecolors=col, lw=0)
        ax.axhline(y - 0.5, color=GREY, lw=0.15)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([LABEL[m] for m in reversed(shown)])
    ax.set_ylim(-0.6, len(shown) - 0.4)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.savefig(path)
    plt.close(fig)


def rate_vs_eps(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.6))
    grid = np.array([0.1, 0.25, 0.5, 1.0])
    ax.plot(grid, grid, color="k", lw=0.5, ls=":")
    dep = summary[summary["eps"].notna() & summary["causal"] & ~summary["extension"] & (summary["status"] == "ok")]
    for m, g in dep.groupby("method"):
        g = g.sort_values("eps")
        ax.plot(g["eps"], g["rate_per_unit_year"].clip(lower=0.003), marker="o", ms=2, label=LABEL[m])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("target false alarms per unit-year")
    ax.set_ylabel("openings per unit-year")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.savefig(path)
    plt.close(fig)


def string_share(summary: pd.DataFrame, path: Path) -> None:
    d = summary[
        (summary["eps"].isna() | (summary["eps"] == PRIMARY_EPS)) & summary["causal"] & (summary["status"] == "ok")
    ]
    d = d[d["n_open"] > 0].sort_values("share_hot_strings")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0))
    y = np.arange(len(d))
    ax.barh(y, d["share_hot_strings"], color=[SKY if e else BLUE for e in d["extension"]], height=0.7)
    ax.axvline(d["hot_module_share"].iloc[0], color=VERMILION, lw=0.6, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in d["method"]])
    ax.set_xlabel("share of openings in strings 1.3 and 1.5")
    ax.set_xlim(0, 1)
    fig.savefig(path)
    plt.close(fig)


def agreement_plot(jac: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 0.95))
    im = ax.imshow(jac.to_numpy(), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(jac)))
    ax.set_yticks(range(len(jac)))
    ax.set_xticklabels([LABEL[m] for m in jac.columns], rotation=90)
    ax.set_yticklabels([LABEL[m] for m in jac.index])
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Jaccard")
    fig.savefig(path)
    plt.close(fig)


def story_score_plot(res: dict, path: Path) -> None:
    """The 2021 paper's view: the story module's outlier score with its 7-day moving average, 2021 estimator."""
    dates = pd.to_datetime(res["dates"])
    hist_end = pd.Timestamp(res["hist_end"])
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.9))
    for key, col, lab in (("v2021_insample", GREY, "in-sample"), ("v2021_static", BLUE, "fit on first 60 days")):
        v = res["story_scores"][key]
        sc = pd.Series(v["score"], index=dates)
        if key == "v2021_insample":
            ax.plot(dates, sc, color=col, lw=0.3, alpha=0.7)
        ax.plot(dates, sc.rolling(7, min_periods=7).mean(), color=col, lw=0.8, label=f"7-day mean, {lab}")
        ax.axhline(v["threshold"], color=col, lw=0.4, ls=":")
    ax.axvspan(dates[0], hist_end, color=GREY, alpha=0.12, lw=0)
    ax.axvline(STORY_FIRST_FLAG, color=VERMILION, lw=0.5, ls="--")
    ax.axvline(MANUAL_SUSPICION, color=GREEN, lw=0.5, ls="--")
    ax.set_ylabel("outlier score of 1.6.7")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    run = _latest_clean("case_main")
    res = _load(run)
    summary = summary_table(res)
    summary.to_csv(OUT / "summary.csv", index=False)
    story = story_table(res)
    story.to_csv(OUT / "story.csv", index=False)
    jac, overlap, cons, top = agreement(res, res["units"])
    jac.to_csv(OUT / "agreement_jaccard.csv")
    overlap.to_csv(OUT / "agreement_top10.csv")
    story_scores_table(res).to_csv(OUT / "story_scores.csv", index=False)
    story_relative(res).to_csv(OUT / "story_relative.csv", index=False)
    cons.to_csv(OUT / "consensus.csv")
    top.to_csv(OUT / "top10.csv", index=False)
    timeline(res, story, FIG / "timeline_1_6_7.pdf")
    rate_vs_eps(summary, FIG / "rate_vs_eps.pdf")
    string_share(summary, FIG / "string_share.pdf")
    agreement_plot(jac, FIG / "agreement.pdf")
    story_score_plot(res, FIG / "story_scores.pdf")
    runs = {"case_main": run.name}
    try:
        inj = _latest_clean("case_inject")
        inject_summary(_load(inj)).to_csv(OUT / "inject_summary.csv", index=False)
        runs["case_inject"] = inj.name
    except (SystemExit, FileNotFoundError):
        print("no clean case_inject run: inject_summary.csv not written")
    (OUT / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    print(runs)


if __name__ == "__main__":
    main()
