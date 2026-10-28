"""PV dumbbell chart: recall of ours vs each competitor at the competitor's alarm count, per alarm type.

Data: ``results/split_baselines/pv.csv``, variant ``D_split``, mode ``matched``. For each alarm type (``outage``;
``persistent`` = lasting step) and competitor (``vs`` in rule_xy, peers_leloux, ali_peer_index, v2021) the row
``method == "ours"`` is our recall at the competitor's false-alarm rate and the row ``method == vs`` is the
competitor's. Thin whiskers (ours above the row, competitor below) are +-1 ``recall_sd``, clipped to [0, 1].
A comparison run on fewer fleets than the others (read from ``fleets_used``) names its fleet in the label (the
Ali outage comparison uses fleet 7333 only).

Run from the repository root::

    uv run python scripts/fig_pv_types.py

Writes ``paper/figures/pv_types.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
PV_CSV = ROOT / "results" / "split_baselines" / "pv.csv"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 90.0
HEIGHT_MM = 62.0

# Palette and type sizes shared with scripts/graphical_abstract.py.
ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
FS_MAIN = 7.5
FS_SMALL = 7.0

TYPES: tuple[tuple[str, str], ...] = (("outage", "Outage"), ("persistent", "Lasting step"))
COMPETITORS: tuple[tuple[str, str], ...] = (
    ("rule_xy", "Severiano-style rule"),
    ("peers_leloux", "Leloux-type peers"),
    ("ali_peer_index", "Ali peer index"),
    ("v2021", "2021 method"),
)
DY = 0.22  # +-1 SD whiskers: ours above the row, competitor below


@dataclass(frozen=True)
class Pair:
    """Recall of ours and of one competitor at the competitor's false-alarm rate."""

    alarm_type: str
    competitor: str
    label: str
    ours: float
    ours_sd: float
    comp: float
    comp_sd: float
    fa_per_unit_year: float


def read_pairs() -> list[Pair]:
    """Read every ours/competitor pair, in plotting order."""
    df = pd.read_csv(PV_CSV)
    df = df[(df["variant"] == "D_split") & (df["mode"] == "matched")]
    all_fleets = max((str(f) for f in df["fleets_used"]), key=lambda f: len(f.split(",")))
    pairs: list[Pair] = []
    for alarm_type, _ in TYPES:
        for comp, name in COMPETITORS:
            sel = df[(df["type"] == alarm_type) & (df["vs"] == comp)].set_index("method")
            ours, them = sel.loc["ours"], sel.loc[comp]
            fleets = str(ours["fleets_used"])
            label = name if fleets == all_fleets else f"{name}\n(fleet {fleets} only)"
            pairs.append(
                Pair(
                    alarm_type,
                    comp,
                    label,
                    float(ours["recall"]),
                    float(ours["recall_sd"]),
                    float(them["recall"]),
                    float(them["recall_sd"]),
                    float(them["fa_per_unit_year"]),
                )
            )
    return pairs


def draw(ax: Axes, pairs: list[Pair]) -> None:
    """Grouped dumbbells with +-1 SD bars and the matched false-alarm rate in a right column."""
    fig = ax.figure
    header_trans = blended_transform_factory(fig.transFigure, ax.transData)
    right_trans = blended_transform_factory(ax.transAxes, ax.transData)
    y = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    for alarm_type, title in TYPES:
        ax.text(
            0.015,
            y,
            title,
            transform=header_trans,
            ha="left",
            va="center",
            fontsize=FS_MAIN,
            color=INK,
            fontweight="bold",
        )
        y -= 1.0
        for p in (q for q in pairs if q.alarm_type == alarm_type):
            yticks.append(y)
            ylabels.append(p.label)
            ax.plot([p.comp, p.ours], [y, y], color=GREY_DARK, linewidth=0.8, zorder=2)
            ax.plot(
                [max(p.comp - p.comp_sd, 0.0), min(p.comp + p.comp_sd, 1.0)],
                [y - DY, y - DY],
                color=GREY_EDGE,
                linewidth=0.7,
                zorder=2,
            )
            ax.plot(
                [max(p.ours - p.ours_sd, 0.0), min(p.ours + p.ours_sd, 1.0)],
                [y + DY, y + DY],
                color=ACCENT,
                linewidth=0.7,
                zorder=2,
            )
            ax.plot(p.comp, y, "o", ms=4.4, mfc=GREY, mec=GREY_EDGE, mew=0.6, zorder=3)
            ax.plot(p.ours, y, "o", ms=4.4, mfc=ACCENT, mec=ACCENT_EDGE, mew=0.6, zorder=4)
            ax.text(
                1.03,
                y,
                f"{p.fa_per_unit_year:.2f}",
                transform=right_trans,
                ha="left",
                va="center",
                fontsize=FS_SMALL,
                color=INK,
            )
            y -= 1.0
        y -= 0.3
    ax.text(
        1.03,
        0.0,
        "false alarms\nper unit-yr",
        transform=right_trans,
        ha="left",
        va="center",
        fontsize=FS_SMALL,
        color=INK_SOFT,
        linespacing=1.0,
    )
    ax.set_yticks(yticks, ylabels)
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_xlim(-0.12, 1.12)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Recall at the competitor's false-alarm rate (±1 SD)", fontsize=FS_MAIN, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_DARK)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, labelsize=FS_SMALL, labelcolor=INK)
    for tick in ax.get_yticklabels():
        tick.set_linespacing(1.0)
    ax.tick_params(axis="x", colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=ACCENT, mec=ACCENT_EDGE, mew=0.6, label="Ours"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=GREY, mec=GREY_EDGE, mew=0.6, label="Competitor"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=FS_SMALL,
        handletextpad=0.2,
        columnspacing=1.0,
        borderaxespad=0.1,
    )


def main() -> None:
    """Render the PV dumbbell chart to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    pairs = read_pairs()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    draw(ax, pairs)
    fig.subplots_adjust(left=0.33, right=0.83, bottom=0.14, top=0.92)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "pv_types.pdf")
    fig.savefig(OUT_DIR / "pv_types.png", dpi=300)
    plt.close(fig)
    for p in pairs:
        print(
            f"{p.alarm_type:10s} {p.competitor:15s} ours {p.ours:.3f}+-{p.ours_sd:.3f} "
            f"comp {p.comp:.3f}+-{p.comp_sd:.3f} at {p.fa_per_unit_year:.3f}/unit-yr  [{p.label}]"
        )


if __name__ == "__main__":
    main()
