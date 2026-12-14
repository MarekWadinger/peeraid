# ruff: noqa: E501
"""Symmetric tuning on wind: recall against budget for four methods, and per-farm differences (review 26, R1).

Reads ``results/review26/R1_pooled_recall.csv`` and ``results/review26/R1_differences.csv``. Full text width, three
panels: (a) recall at budgets of exempt false alarms, (b) at budgets of all openings, (c) per-farm recall differences
of our one-day alarm against the duration rule and the per-test peer rule at 2.2 exempt false alarms per turbine-year.
Run from the repository root::

    uv run python scripts/fig_symmetric.py

Writes ``paper/figures/symmetric.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "review26"
OUT_DIR = ROOT / "paper" / "figures"
INK_SOFT = "#52514e"
GRID = "#d9d8d4"
MC = figstyle.METHOD_COLOR
# method -> (label, colour, line style, marker, marker face); each method in its colour across the paper, and each
# with its own marker or line style, so the four read without colour.
METHODS = {
    "ours_1d": ("PeerAID, 0 d", MC["peeraid"], "-", "o", MC["peeraid"]),
    "ours_3d": ("PeerAID, 2 d", MC["peeraid_2d"], "--", "o", "white"),
    "leloux_pub": ("Peer rule (Leloux 2014), 0 d", MC["peer"], "-", "^", MC["peer"]),
    "rule_xy": ("Duration rule (Severiano 2026), 2 d", MC["duration"], "-", "s", MC["duration"]),
}
FARMS = (("hot", "Hill of Towie"), ("penmanshiel", "Penmanshiel"), ("kelmarsh", "Kelmarsh"), ("pooled", "Pooled"))
PAIRS = (("rule_xy", "vs duration rule", MC["duration"], "s"), ("leloux_pub", "vs peer rule", MC["peer"], "^"))
DODGE = 0.06  # log-axis offset factor so the error bars of the four methods do not overlap


def _curves(ax: plt.Axes, pooled: pd.DataFrame, kind: str, xlabel: str) -> None:
    sub = pooled[pooled["mode"].str.startswith(kind)].copy()
    sub["budget"] = sub["mode"].str.removeprefix(kind).astype(float)
    for i, (m, (lab, col, ls, mk, face)) in enumerate(METHODS.items()):
        c = sub[sub["method"] == m].sort_values("budget")
        x = c["budget"] * (1 + DODGE * (i - 1.5))
        ax.errorbar(x, c["recall_a"], yerr=[c["recall_a"] - c["recall_a_lo"], c["recall_a_hi"] - c["recall_a"]],
                    color=col, ls=ls, lw=1.1, marker=mk, ms=4, mfc=face, mec=col, mew=0.8, elinewidth=0.6, capsize=0,
                    label=lab, zorder=3)  # fmt: skip
    budgets = sorted(sub["budget"].unique())
    ax.set_xscale("log")
    ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] / 1.35, budgets[-1] * 1.35)
    ax.set_ylim(0.2, 0.95)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)


def _forest(ax: plt.Axes, diffs: pd.DataFrame) -> None:
    d = diffs[(diffs["mode"] == "false2.2") & (diffs["a"] == "ours_1d") & (diffs["bin"] == "all")]
    for j, (b, _lab, col, mk) in enumerate(PAIRS):
        for i, (scope, _) in enumerate(FARMS):
            r = d[(d["b"] == b) & (d["scope"] == scope)].iloc[0]
            y = i + (j - 0.5) * 0.28
            ax.errorbar(r["diff_a_minus_b"], y, xerr=[[r["diff_a_minus_b"] - r["diff_lo"]], [r["diff_hi"] - r["diff_a_minus_b"]]],
                        color=col, marker="D" if scope == "pooled" else mk, ms=4.5 if scope == "pooled" else 4, mfc=col, mec=col,
                        elinewidth=0.8, capsize=0, ls="none", zorder=3)  # fmt: skip
    ax.axvline(0, color=INK_SOFT, lw=0.5)
    ax.set_yticks(range(len(FARMS)), [name for _, name in FARMS])
    ax.invert_yaxis()
    ax.set_xlabel("recall, PeerAID minus method")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main() -> None:
    mpl.rcParams.update({"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    figstyle.apply()
    pooled = pd.read_csv(RES / "R1_pooled_recall.csv")
    pooled = pooled[pooled["scope"] == "pooled"]
    diffs = pd.read_csv(RES / "R1_differences.csv")
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.TEXT_MM / figstyle.MM_PER_INCH, 66 / figstyle.MM_PER_INCH),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]}, constrained_layout=True)  # fmt: skip
    _curves(axes[0], pooled, "false", "budget, exempt false alarms\nper turbine-year")
    axes[0].set_ylabel("recall of labelled stops")
    _curves(axes[1], pooled, "open", "budget, alarms\nper turbine-year")
    axes[1].tick_params(labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=figstyle.FS_SMALL, handlelength=2.2
    )
    _forest(axes[2], diffs)
    for ax, title in zip(axes, ("(a)", "(b)", "(c) budget 2.2"), strict=True):
        ax.set_title(title, loc="left", fontsize=figstyle.FS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "symmetric.pdf")
    fig.savefig(OUT_DIR / "symmetric.png", dpi=300)


if __name__ == "__main__":
    main()
