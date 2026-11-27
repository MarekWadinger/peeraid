# ruff: noqa: E501
"""Where waiting costs: share of stops and recall of the one- and three-day trigger by deficit days, per farm (M1).

Reads ``results/review/M1_deficit_day_bins.csv`` (bins counted at each farm's matched three-day cut, both triggers at
the duration rule's false-alarm count). Full text width: top row the share of stops per bin, bottom row the recall of
each trigger per bin, one column per farm and the pool. Run from the repository root::

    uv run python scripts/fig_deficit_days.py

Writes ``paper/figures/deficit_days.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "review" / "M1_deficit_day_bins.csv"
OUT_DIR = ROOT / "paper" / "figures"
# PeerAID without on-delay filled blue, with a two-day on-delay hatched light blue: fill and colour both differ.
OURS = figstyle.METHOD_COLOR["peeraid"]
OURS_2D = figstyle.METHOD_COLOR["peeraid_2d"]
SHARE = "#8f8e88"
INK_SOFT = "#52514e"
SCOPES = (("hot", "Hill of Towie"), ("penmanshiel", "Penmanshiel"), ("kelmarsh", "Kelmarsh"), ("pooled", "Pooled"))
BINS = ("0-1", "2", ">=3")
BIN_LABELS = ("0–1", "2", r"$\geq 3$")


def main() -> None:
    mpl.rcParams.update(
        {"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "hatch.linewidth": 0.6}
    )
    figstyle.apply()
    df = pd.read_csv(CSV)
    df = df[df["bin_kind"] == "deficit_days_c3"]
    fig, axes = plt.subplots(2, 4, figsize=(figstyle.TEXT_MM / figstyle.MM_PER_INCH, 65 / figstyle.MM_PER_INCH), sharex=True,
                             sharey="row", gridspec_kw={"height_ratios": [0.8, 1.2]}, constrained_layout=True)  # fmt: skip
    x = np.arange(len(BINS))
    w = 0.36
    for j, (scope, name) in enumerate(SCOPES):
        d = df[df["scope"] == scope].set_index("bin").loc[list(BINS)]
        share = d["n_faults"] / d["n_faults"].sum()
        top, bot = axes[0, j], axes[1, j]
        top.bar(x, share, width=0.6, color=SHARE, lw=0)
        for xi, (sh, n) in enumerate(zip(share, d["n_faults"], strict=True)):
            top.text(xi, sh + 0.02, f"{n:d}", ha="center", va="bottom", fontsize=figstyle.FS_SMALL, color=INK_SOFT)
        top.set_title(name, fontsize=figstyle.FS)
        bot.bar(x - w / 2, d["recall_1d"], width=w, color=OURS, lw=0, label="PeerAID, 0 d")
        bot.bar(x + w / 2, d["recall_3d"], width=w, facecolor="white", edgecolor=OURS_2D, hatch="////", lw=0.8,
                label="PeerAID, 2 d")  # fmt: skip
        for ax in (top, bot):
            ax.spines[["top", "right"]].set_visible(False)
            figstyle.grid(ax, "y")
        bot.set_xticks(x, BIN_LABELS)
    axes[0, 0].set_ylim(0, 0.75)
    axes[0, 0].set_ylabel("share of stops")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_ylabel("recall")
    fig.supxlabel("deficit days in the stop", fontsize=figstyle.FS)
    # The trigger key sits in the x-label line, under the recall row it explains, and costs no height of its own.
    fig.canvas.draw()
    x0 = axes[1, 0].get_position().x0
    fig.set_layout_engine("none")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(x0, 0.0), ncol=2, frameon=False, borderpad=0.25,
               borderaxespad=0, fontsize=figstyle.FS_SMALL)  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "deficit_days.pdf")
    fig.savefig(OUT_DIR / "deficit_days.png", dpi=300)


if __name__ == "__main__":
    main()
