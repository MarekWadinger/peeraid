# ruff: noqa: E501
"""Recall against exempt false alarms per turbine-year for the 1-day and 3-day outage trigger (pooled wind).

Reads only ``results/trigger_budget/curves.csv`` (built by ``experiments/trigger_budget_summarise.py``). Column width.
Run from the repository root::

    uv run python scripts/fig_trigger_budget.py

Writes ``paper/figures/trigger_budget.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patheffects

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "trigger_budget" / "curves.csv"
OUT_DIR = ROOT / "paper" / "figures"
ACCENT = "#d95926"
GREY = "#8f8e88"
INK_SOFT = "#52514e"
WIDTH_MM, HEIGHT_MM = figstyle.COLUMN_MM, 86.0
MM_PER_INCH = figstyle.MM_PER_INCH

# method -> (label, (dx, dy) in points, horizontal alignment)
POINTS = {
    "rule_xy": ("Duration rule, 2-day on-delay", (6, 2), "left"),
    "peers_leloux": ("Peer rule (Leloux),\n2-day on-delay", (-14, 17), "center"),
    "leloux_pub": ("Peer rule (Leloux),\nno on-delay", (5, -7), "left"),
    "v2021": ("2021 method", (-5, 0), "right"),
    "papatheou_evs": ("Prediction rule\n(Papatheou), no on-delay", (5, 2), "left"),
}
# our curves, labelled on the line: method -> (label, line style, (x, y) of the label in data units, alignment)
CURVES = {
    "ours_1d": ("Ours, no on-delay", "-", (0.36, 0.62), "right"),
    "ours_3d": ("Ours, 2-day on-delay", "--", (0.0075, 0.13), "left"),
}
HALO = [patheffects.withStroke(linewidth=2.2, foreground="white")]  # dotted lines pass behind labels, not through
# (x, label, side of the line): two-line labels above the axes, left or right of their line.
REFS = (
    (0.5, "0.5 component-\nfailure stops", "right"),
    (3.3, "3.3 onshore failures\n(spare part)", "right"),
    (8.0, "8 offshore\ncorrective visits", "left"),
)


def main() -> None:
    mpl.rcParams.update(
        {"pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5}
    )  # fmt: skip
    figstyle.apply()
    df = pd.read_csv(CSV)
    df = df[df.scope == "pooled"]
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH), constrained_layout=True)
    for x, label, ha in REFS:
        ax.axvline(x, color=GREY, lw=0.5, ls=":", zorder=0)
        xt = x * 1.04 if ha == "left" else x / 1.04
        ax.text(xt, 1.02, label, rotation=90, fontsize=figstyle.FS_SMALL, color=INK_SOFT, va="bottom", ha=ha,
                linespacing=1.0)  # fmt: skip
    for m, (lab, ls, xy, ha) in CURVES.items():
        c = df[(df.method == m) & (df.false_per_turbine_year > 0)].sort_values("false_per_turbine_year")
        ax.plot(c.false_per_turbine_year, c.recall, color=ACCENT, ls=ls, lw=1.2, zorder=3)
        ax.text(*xy, lab, fontsize=figstyle.FS_SMALL, color=ACCENT, ha=ha, va="center")
    for m, (lab, off, ha) in POINTS.items():
        p = df[(df.method == m) & (df.kind == "competitor")].iloc[0]
        ax.scatter(p.false_per_turbine_year, p.recall, s=14, color=GREY, edgecolor="#6f6e69", lw=0.4, zorder=4)
        ax.annotate(
            lab,
            (p.false_per_turbine_year, p.recall),
            xytext=off,
            textcoords="offset points",
            fontsize=figstyle.FS_SMALL,
            color=INK_SOFT,
            ha=ha,
            va="center",
            linespacing=1.0,
            path_effects=HALO,
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.003, 60)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("false alarms per turbine-year")
    ax.set_ylabel("recall of labelled stops")
    ax.spines[["top", "right"]].set_visible(False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "trigger_budget.pdf")
    fig.savefig(OUT_DIR / "trigger_budget.png", dpi=300)


if __name__ == "__main__":
    main()
