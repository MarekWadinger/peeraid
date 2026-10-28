"""Module 1.6.7 of the SolarEdge fleet over time, with the alarm openings of each method (double column, 19 cm).

Top panel: the module's yield over the median of its string (7-day median; days with a string median of at least
1.5 kWh), from ``results/journal_extras/case_ratio.csv``. Lower panel: one row per method with its alarm openings on
this module (``results/journal_extras/case_story.csv``); ours split by alarm type, the 2021 method and the competitors
in grey. Dotted lines: 16 Aug 2021 (7-day ratio first below 0.97) and 5 Aug 2021 (the 2021 paper's in-sample date).
The shaded span is the 60-row history that no method scores. The data are unlabelled: descriptive only.

Run from the repository root::

    uv run python scripts/fig_case_timeline.py

Writes ``paper/figures/case_timeline.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[1]
RATIO = ROOT / "results" / "journal_extras" / "case_ratio.csv"
STORY = ROOT / "results" / "journal_extras" / "case_story.csv"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 190.0
HEIGHT_MM = 85.0
MM_PER_INCH = 25.4

ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

FS = 7.0
PAPER_2021 = pd.Timestamp("2021-08-05")
RATIO_FIRST = pd.Timestamp("2021-08-16")
ROWS = [
    ("ours", "outage", "ours, outage"),
    ("ours", "persistent", "ours, persistent"),
    ("ours", "data", "ours, data"),
    ("v2021", None, "2021 method"),
    ("rule_xy", None, "rule_xy"),
    ("peers_leloux", None, "Leloux"),
    ("ali_peer_index", None, "Ali peer index"),
]
MARKER = {"outage": "v", "persistent": "s", "data": "D"}


def draw_ratio(ax: Axes, ratio: pd.DataFrame) -> None:
    """Top panel: 7-day median ratio of module 1.6.7 to its string median."""
    ax.plot(ratio["date"], ratio["ratio_7d"], color=ACCENT, lw=1.3, zorder=3)
    ax.axhline(1.0, color=GREY_EDGE, lw=0.5, zorder=1)
    ax.axhline(0.97, color=GREY_EDGE, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Ratio to string median\n(7-day median)", fontsize=FS, color=INK)


def draw_events(ax: Axes, story: pd.DataFrame) -> None:
    """Lower panel: openings per method and alarm type as event rows."""
    for i, (method, kind, label) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        s = story[story["method"] == method]
        if kind is not None:
            s = s[s["type"] == kind]
        d = pd.to_datetime(s["open"])
        if method == "ours":
            ax.scatter(d, [y] * len(d), marker=MARKER[str(kind)], s=22, color=ACCENT, edgecolor=ACCENT_EDGE, lw=0.5,
                       zorder=3)  # fmt: skip
        else:
            ax.scatter(d, [y] * len(d), marker="|", s=70, color=GREY_DARK, lw=1.0, zorder=3)
        ax.text(1.005, y, f"{label} ({len(d)})", transform=ax.get_yaxis_transform(), fontsize=FS,
                color=ACCENT_EDGE if method == "ours" else INK_SOFT, va="center", ha="left")  # fmt: skip
    ax.set_ylim(-0.7, len(ROWS) - 0.3)
    ax.set_yticks([])


def main() -> None:
    """Render the case timeline to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )
    ratio = pd.read_csv(RATIO, parse_dates=["date"])
    story = pd.read_csv(STORY)
    hist_end = ratio["date"].iloc[60]
    fig, (a1, a2) = plt.subplots(
        2, 1, sharex=True, figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH),
        gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.08},
    )  # fmt: skip
    draw_ratio(a1, ratio)
    draw_events(a2, story)
    for ax in (a1, a2):
        ax.axvspan(ratio["date"].iloc[0], hist_end, color="#ececea", lw=0, zorder=0)
        ax.axvline(RATIO_FIRST, color=INK_SOFT, lw=0.7, ls=(0, (1, 2)), zorder=2)
        ax.axvline(PAPER_2021, color=GREY_DARK, lw=0.7, ls=(0, (1, 2)), zorder=2)
        ax.tick_params(labelsize=FS, colors=INK, length=2.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a1.text(PAPER_2021, 1.17, "5 Aug\n(2021 paper)", ha="right", va="bottom", fontsize=FS, color=INK_SOFT,
            clip_on=False)  # fmt: skip
    a1.text(RATIO_FIRST, 1.17, "16 Aug\n(ratio < 0.97)", ha="left", va="bottom", fontsize=FS, color=INK_SOFT,
            clip_on=False)  # fmt: skip
    a1.text(ratio["date"].iloc[1], 0.06, "history", fontsize=FS, color=INK_SOFT)
    a2.set_xlim(ratio["date"].iloc[0], ratio["date"].iloc[-1])
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    a2.xaxis.set_major_locator(mdates.MonthLocator())
    fig.subplots_adjust(left=0.085, right=0.86, top=0.88, bottom=0.09)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "case_timeline.pdf")
    fig.savefig(OUT_DIR / "case_timeline.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
