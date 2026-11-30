# ruff: noqa: E501
"""Holding a budget forward: realised over target count per farm-year, cut set on the previous year (budget_forward).

Reads ``results/budget_forward/farm_years.csv`` (single-year calibration, the two primary targets). Column width.
Run from the repository root::

    uv run python scripts/fig_budget_forward.py

Writes ``paper/figures/budget_forward.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "budget_forward" / "farm_years.csv"
OUT_DIR = ROOT / "paper" / "figures"
INK_SOFT = "#52514e"
FARMS = (("hot", "Hill of Towie"), ("penmanshiel", "Penmanshiel"), ("kelmarsh", "Kelmarsh"))
HEIGHT_MM = 68.5  # was 72 with a two-row legend; the one-row key frees one text line, the axes keep their height
# (kind, rate) -> (label, colour, marker, x offset); the legend names the unit once, ahead of both targets
TARGETS = {
    ("open", 2.0): ("2.0 alarms", figstyle.OKABE["black"], "o", -0.17),
    ("false_ex", 3.3): ("3.3 exempt false alarms", figstyle.OKABE["black"], "s", 0.17),
}


def main() -> None:
    mpl.rcParams.update({"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    figstyle.apply()
    df = pd.read_csv(CSV)
    df = df[df["variant"] == "single"]
    fig, ax = plt.subplots(
        figsize=(figstyle.COLUMN_MM / figstyle.MM_PER_INCH, HEIGHT_MM / figstyle.MM_PER_INCH), constrained_layout=True
    )
    for edge in (0.8, 1.25):  # dashed, not shaded: the grey band means the alarm budget in the other figures
        ax.axhline(edge, color=INK_SOFT, lw=0.6, ls="--", zorder=1)
    ax.axhline(1.0, color=INK_SOFT, lw=0.5, zorder=1)
    ticks, labels, x0 = [], [], 0
    for farm, name in FARMS:
        years = sorted(df.loc[df["farm"] == farm, "test_year"].unique())
        for k, y in enumerate(years):
            ticks.append(x0 + k)
            labels.append(f"{y % 100:02d}")
        ax.text(
            x0 + (len(years) - 1) / 2, 3.6, name, ha="center", va="bottom", fontsize=figstyle.FS_SMALL, color=INK_SOFT
        )
        for (kind, rate), (lab, col, mk, dx) in TARGETS.items():
            c = df[(df["farm"] == farm) & (df["kind"] == kind) & (df["rate"] == rate)].sort_values("test_year")
            xs = [x0 + years.index(y) + dx for y in c["test_year"]]
            ax.scatter(
                xs,
                c["ratio"],
                s=14,
                marker=mk,
                color=col if kind == "open" else "white",
                edgecolor=col,
                lw=0.5,
                zorder=3,
                label=lab if farm == "hot" else None,
            )
        x0 += len(years) + 1
        if farm != FARMS[-1][0]:
            ax.axvline(x0 - 1, color="#d9d8d4", lw=0.5, zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 3.0], ["0.25", "0.5", "0.8", "1", "1.25", "2", "3"])
    ax.minorticks_off()
    ax.set_ylim(0.2, 4.4)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.7, x0 - 1.3)
    ax.set_xlabel("scored year (20xx), threshold set on the year before")
    ax.set_ylabel("realised count / target")
    ax.spines[["top", "right"]].set_visible(False)
    figstyle.grid(ax, "y")
    handles, labels = ax.get_legend_handles_labels()
    lead = Line2D([], [], linestyle="none", marker="none")
    fig.legend(
        [lead, *handles],
        ["target per turbine-year:", *labels],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=figstyle.FS_SMALL,
        handletextpad=0.2,
        handlelength=1.0,
        columnspacing=0.8,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "budget_forward.pdf")
    fig.savefig(OUT_DIR / "budget_forward.png", dpi=300)


if __name__ == "__main__":
    main()
