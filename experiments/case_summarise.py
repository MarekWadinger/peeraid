"""Summarise the SolarEdge case study: results/case/*.csv and results/case/figures/*.pdf (figures read the CSVs / result
files only, never the data).

Run: uv run python experiments/case_summarise.py   (the latest clean run of case_main and of case_inject)

- summary.csv: one row per (method, epsilon): rate, operator load, fleet-wide share, string concentration;
- story.csv: module 1.6.7 per method (first alarm, ticket lengths, rank, tickets);
- agreement_jaccard.csv, consensus.csv, top10.csv: overlap of the alarmed-module sets (epsilon = 0.5 / published level);
- inject_summary.csv: the injected-fault check (mean and sd over seeds), kept apart from the label-free results;
- figures: timeline_1_6_7.pdf, rate_vs_eps.pdf, string_share.pdf, agreement.pdf (8.4 cm wide, vector).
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
        rec["rate_over_eps"] = (m["rate_per_unit_year"] / r["eps"]) if r["eps"] else np.nan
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
                "extension": r["extension"], "n_tickets": s["n_tickets"], "first_open": s["first_open"],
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
        if r["metrics"]["n_modules_alarmed"] == 0:
            continue
        out.append(r)
    return out


def agreement(res: dict, units: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = primary_rows(res)
    sets = {
        r["method"]: {u for u, n in zip(units, r["metrics"]["arrays"]["unit_open"], strict=True) if n > 0} for r in rows
    }
    names = list(sets)
    jac = pd.DataFrame(
        [[len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for b in names] for a in names], index=names, columns=names
    )
    top = []
    for r in rows:
        ser = pd.Series(r["metrics"]["arrays"]["unit_days"], index=units)
        op = pd.Series(r["metrics"]["arrays"]["unit_open"], index=units)
        order = (
            pd.DataFrame({"days": ser, "open": op})
            .sort_index()
            .sort_values(["days", "open"], ascending=False, kind="stable")
        )
        order = order[order["days"] > 0].head(10)
        top.append({"method": r["method"], "n_alarmed": len(sets[r["method"]]), "top10": " ".join(order.index)})
    frozen = [r for r in rows if not r["extension"]]
    cons = pd.DataFrame(
        {
            "alarmed_by": pd.Series({u: sum(u in sets[r["method"]] for r in frozen) for u in units}),
            "openings": pd.Series(np.sum([r["metrics"]["arrays"]["unit_open"] for r in frozen], axis=0), index=units),
        }
    )
    cons["string"] = [u.rsplit(".", 1)[0] for u in cons.index]
    cons = cons.sort_values(["alarmed_by", "openings"], ascending=False, kind="stable")
    cons["n_methods"] = len(frozen)
    return jac, cons, pd.DataFrame(top)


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    run = _latest_clean("case_main")
    res = _load(run)
    summary = summary_table(res)
    summary.to_csv(OUT / "summary.csv", index=False)
    story = story_table(res)
    story.to_csv(OUT / "story.csv", index=False)
    jac, cons, top = agreement(res, res["units"])
    jac.to_csv(OUT / "agreement_jaccard.csv")
    cons.to_csv(OUT / "consensus.csv")
    top.to_csv(OUT / "top10.csv", index=False)
    timeline(res, story, FIG / "timeline_1_6_7.pdf")
    rate_vs_eps(summary, FIG / "rate_vs_eps.pdf")
    string_share(summary, FIG / "string_share.pdf")
    agreement_plot(jac, FIG / "agreement.pdf")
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
