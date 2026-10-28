"""Graphical abstract for the Control Engineering Practice submission.

Draws a 13 cm x 5 cm landscape panel (problem -> method -> result) entirely with
matplotlib shapes; no external or generated images. The result block reads, from
the on-delay ablation ``results/review/B_on_delay.csv`` (pooled wind, all stops),
the recall of our alarm with a 1-day and a 3-day trigger and of the published
duration rule (3-day), all at the duration rule's false-alarm count.

Run from the repository root::

    uv run python scripts/graphical_abstract.py

Writes ``paper/figures/graphical_abstract.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "review" / "B_on_delay.csv"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 130.0
HEIGHT_MM = 50.0
MM_PER_INCH = 25.4

# One meaning per colour: orange = a real fault (and the faulty unit) only; methods are
# told apart by ink vs light grey. Orange and dark ink are both much darker than the
# light grey, so the marks stay apart in greyscale.
ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
OURS = "#3d3c38"
OURS_EDGE = "#2b2a27"
EDGE_LW = 0.4

FS_MAIN = 7.5
FS_SMALL = 7.0

ROUND_EDGE = {ACCENT: ACCENT_EDGE, GREY: GREY_EDGE, OURS: OURS_EDGE}

# Shared guidelines (mm) that all three panels snap to.
TOP = 48.5  # top of bell columns, middle header, result title
GROUND = 15.5  # turbine bases, trigger boxes, bell pile
CAPTION_TOP = 10.5


@dataclass(frozen=True)
class Comparison:
    """Recall of three alarms at the duration rule's false-alarm count (pooled wind, recorded stops)."""

    ours_1d: float
    ours_3d: float
    rule_3d: float
    false_per_unit_year: float
    n_faults: int


def read_comparison(path: Path = CSV) -> Comparison:
    """Read the on-delay ablation pairs matched to the published duration rule's false-alarm count."""
    df = pd.read_csv(path)
    df = df[(df["scope"] == "pooled") & (df["bin"] == "all") & (df["b"] == "rule_xy|published")].set_index("a")
    one = df.loc["ours_1d|matched:rule_xy"]
    three = df.loc["ours_3d|matched:rule_xy"]
    for col in ("false_per_unit_year_a", "recall_b", "n_faults"):
        if not math.isclose(float(one[col]), float(three[col]), rel_tol=1e-9):
            msg = f"pairs differ in {col}; the three bars are not at one operating point"
            raise ValueError(msg)
    return Comparison(
        ours_1d=float(one["recall_a"]),
        ours_3d=float(three["recall_a"]),
        rule_3d=float(one["recall_b"]),
        false_per_unit_year=float(one["false_per_unit_year_a"]),
        n_faults=int(one["n_faults"]),
    )


def _shape(ax: Axes, pts: list[tuple[float, float]], color: str, z: float = 2.0, alpha: float = 1.0) -> None:
    """Add a flat-filled polygon with the shared thin outline."""
    ax.add_patch(
        Polygon(
            pts, closed=True, facecolor=color, edgecolor=ROUND_EDGE[color], linewidth=EDGE_LW, zorder=z, alpha=alpha
        )
    )


def turbine(ax: Axes, x: float, y: float, h: float, color: str = GREY) -> None:
    """Draw a wind turbine with its tower foot at (x, y) and tower height h (mm).

    Tapered tower, small rounded nacelle behind the hub, round hub and three
    leaf-shaped blades of length h/2 at a fixed angle (one blade straight up).
    """
    hub = (x, y + h)
    _shape(ax, [(x - 0.07 * h, y), (x + 0.07 * h, y), (x + 0.025 * h, y + h), (x - 0.025 * h, y + h)], color)
    nw, nh = 0.2 * h, 0.1 * h
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.05 * h, hub[1] - nh / 2),
            nw,
            nh,
            boxstyle=f"round,pad=0,rounding_size={0.4 * nh}",
            facecolor=color,
            edgecolor=ROUND_EDGE[color],
            linewidth=EDGE_LW,
            zorder=2.05,
        )
    )
    blade = 0.5 * h
    # Leaf profile along the blade: (fraction of length, half-width as fraction of length).
    profile = [(0.0, 0.035), (0.22, 0.075), (0.6, 0.045), (1.0, 0.0)]
    for k in range(3):
        a = math.radians(90.0 + 120.0 * k)
        ux, uy = math.cos(a), math.sin(a)
        nx, ny = -uy, ux
        # Asymmetric blade: leading edge nearly straight, trailing edge bulged.
        lead = [
            (hub[0] + blade * (f * ux + 0.3 * w * nx), hub[1] + blade * (f * uy + 0.3 * w * ny)) for f, w in profile
        ]
        trail = [(hub[0] + blade * (f * ux - w * nx), hub[1] + blade * (f * uy - w * ny)) for f, w in profile]
        _shape(ax, lead + trail[::-1], color, z=2.1)
    ax.add_patch(Circle(hub, 0.065 * h, facecolor=color, edgecolor=ROUND_EDGE[color], linewidth=EDGE_LW, zorder=2.2))


def bell(ax: Axes, x: float, y: float, s: float, color: str, z: float = 3.0, alpha: float = 1.0) -> None:
    """Draw an upright alarm-bell icon of height s (mm), centred on x, bottom at y."""
    dome = [(x + 0.3 * s * math.cos(t), y + 0.62 * s + 0.3 * s * math.sin(t)) for t in np.linspace(math.pi, 0.0, 12)]
    body = [(x - 0.5 * s, y + 0.2 * s), (x - 0.38 * s, y + 0.32 * s), (x - 0.3 * s, y + 0.62 * s)]
    body += dome + [(x + 0.3 * s, y + 0.62 * s), (x + 0.38 * s, y + 0.32 * s), (x + 0.5 * s, y + 0.2 * s)]
    _shape(ax, body, color, z=z, alpha=alpha)
    for cy, r in ((0.1, 0.11), (0.95, 0.07)):
        ax.add_patch(Circle((x, y + cy * s), r * s, facecolor=color, edgecolor="none", zorder=z, alpha=alpha))


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], lw: float = 1.3, head: float = 4.0) -> None:
    """Draw a dark-grey arrow between two points (mm)."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>,head_length=1.5,head_width=0.9",
            mutation_scale=head,
            linewidth=lw,
            color=GREY_DARK,
            shrinkA=0.0,
            shrinkB=0.0,
        )
    )


def panel_label(ax: Axes, x: float, text: str) -> None:
    """Bold two-line takeaway under a block."""
    ax.text(
        x, CAPTION_TOP, text, ha="center", va="top", fontsize=FS_MAIN, fontweight="bold", color=INK, linespacing=1.15
    )


def problem_block(ax: Axes) -> None:
    """Fleet of identical turbines, each with an endless column of alarms."""
    xs = np.linspace(3.2, 27.2, 5)
    faulty = 3
    h = 6.6
    for i, x in enumerate(xs):
        turbine(ax, float(x), GROUND, h, ACCENT if i == faulty else GREY)
    ax.plot([0.5, 39.0], [GROUND, GROUND], color=GREY, linewidth=0.8, solid_capstyle="round")

    # One upright column of identical bells per turbine, from just above the rotor to the
    # shared top line, fading over the last bells so the stream reads as endless.
    y0, step, size = GROUND + 1.5 * h + 1.1, 2.5, 2.0
    n_rows = math.floor((TOP - size - y0) / step) + 1
    fade = {n_rows - 3: 0.75, n_rows - 2: 0.5, n_rows - 1: 0.25}
    real = {(1, 4), (3, 1), (4, 2)}  # (column, row) of the three real faults
    for col, x in enumerate(xs):
        for row in range(n_rows):
            color = ACCENT if (col, row) in real else GREY
            bell(ax, float(x), y0 + row * step, size, color, alpha=fade.get(row, 1.0))

    # Direct labels instead of a legend, right of the last column.
    lx = xs[-1] + 2.6
    y_real = y0 + 2 * step + 0.5 * size
    ax.plot([xs[-1] + 1.2, lx - 0.4], [y_real, y_real], color=INK_SOFT, linewidth=0.6)
    ax.text(lx, y_real, "real\nfault", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.05)
    ax.text(lx, y_real + 6.5, "false\nalarms", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.05)

    panel_label(ax, 20.0, "Alarm flood: crews can\nfollow up only a few")


def _day_cells(ax: Axes, x0: float, y: float, bad: set[int], n: int = 6) -> list[float]:
    """Row of day cells (orange = a day of the fault stop); returns the cell centres."""
    w, gap = 2.6, 0.45
    centres = []
    for i in range(n):
        color = ACCENT if i in bad else GREY
        ax.add_patch(
            FancyBboxPatch(
                (x0 + i * (w + gap), y),
                w,
                w,
                boxstyle="round,pad=0,rounding_size=0.4",
                facecolor=color,
                edgecolor=ROUND_EDGE[color],
                linewidth=EDGE_LW,
            )
        )
        centres.append(x0 + i * (w + gap) + w / 2)
    return centres


def _trigger_box(ax: Axes, x0: float, x1: float, days: int, outcome: str, fires: bool) -> None:
    """One trigger variant: title, the fault stop as day cells, and whether the alarm fires."""
    y0, y1 = GROUND, 35.0
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=1.2",
            facecolor="white",
            edgecolor=GREY_DARK,
            linewidth=0.8,
        )
    )
    cx = 0.5 * (x0 + x1)
    unit = "day" if days == 1 else "days"
    ax.text(
        cx,
        y1 - 1.0,
        f"alarm after\n{days} bad {unit}",
        ha="center",
        va="top",
        fontsize=FS_MAIN,
        fontweight="bold",
        color=INK,
        linespacing=1.1,
    )
    n = 6
    strip_w = n * 2.6 + (n - 1) * 0.45
    centres = _day_cells(ax, cx - strip_w / 2, 22.6, bad={2, 3}, n=n)
    if fires:
        bell(ax, centres[2], 25.6, 2.2, ACCENT)
    ax.text(cx, y0 + 0.9, outcome, ha="center", va="bottom", fontsize=FS_SMALL, color=INK_SOFT, linespacing=1.05)


def method_block(ax: Axes) -> None:
    """The unit's daily energy against its peers with a 2-day stop, judged by two triggers."""
    x0, x1 = 44.5, 89.0
    ax.text(x0, TOP, "daily energy, unit vs peers", ha="left", va="top", fontsize=FS_SMALL, color=INK_SOFT)
    ratio = np.array([1.02, 0.97, 1.04, 0.99, 0.05, 0.04, 1.01, 0.96, 1.03, 0.98, 1.0, 0.97])
    days = np.arange(ratio.size)
    y_zero, y_one = 38.2, 44.0
    xs = x0 + 0.5 + days * (x1 - x0 - 12.0) / (ratio.size - 1)
    ys = y_zero + ratio * (y_one - y_zero)
    y_cut = y_zero + 0.5 * (y_one - y_zero)
    ax.plot([xs[0], xs[-1]], [y_cut, y_cut], color=GREY_DARK, linewidth=0.8, linestyle=(0, (2.2, 1.6)))
    ax.plot(xs, ys, color=GREY_DARK, linewidth=1.0, solid_joinstyle="round", zorder=3)
    bad = ratio < 0.5
    ax.scatter(xs[~bad], ys[~bad], s=5, color=GREY_DARK, linewidths=0, zorder=4)
    ax.scatter(xs[bad], ys[bad], s=14, color=ACCENT, edgecolors="white", linewidths=0.4, zorder=5)
    ax.text(xs[-1] + 1.2, y_cut, "bad-day\nlimit", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.0)
    ax.text(
        0.5 * (xs[4] + xs[5]), y_zero - 1.7, "2-day stop", fontsize=FS_SMALL, color=INK_SOFT, ha="center", va="center"
    )

    _trigger_box(ax, x0, 65.8, 1, "fires on\nday 1", fires=True)
    _trigger_box(ax, 67.7, x1, 3, "misses a\n2-day stop", fires=False)

    panel_label(ax, 66.75, "At equal false alarms,\nthe trigger decides")


def result_block(ax: Axes, cmp: Comparison) -> None:
    """Real faults found by trigger length, all at the duration rule's false-alarm count."""
    bx = 96.5
    scale = 20.0
    bar_h = 2.8
    # Orange marks real faults only: a small orange bell keys the title; bars are coloured by method.
    bell(ax, bx - 0.6, TOP - 2.2, 2.2, ACCENT)
    ax.text(bx + 1.1, TOP, "Real faults found", fontsize=FS_SMALL, color=INK, va="top")
    groups = [
        ("1-day trigger", 43.6, [("ours", cmp.ours_1d, OURS)]),
        ("3-day trigger", 36.4, [("ours", cmp.ours_3d, OURS), ("duration rule", cmp.rule_3d, GREY)]),
    ]
    centres = []
    for heading, y_head, bars in groups:
        ax.text(bx, y_head, heading, fontsize=FS_SMALL, color=INK_SOFT, va="center")
        y_bar = y_head - 1.7 - bar_h
        for name, value, color in bars:
            ax.add_patch(
                FancyBboxPatch(
                    (bx, y_bar),
                    value * scale,
                    bar_h,
                    boxstyle="round,pad=0,rounding_size=0.5",
                    facecolor=color,
                    edgecolor=ROUND_EDGE[color],
                    linewidth=EDGE_LW,
                )
            )
            yc = y_bar + bar_h / 2
            centres.append(yc)
            x_end = bx + value * scale
            ax.text(x_end + 1.0, yc, f"{value:.0%}", fontsize=FS_MAIN, fontweight="bold", color=INK, va="center")
            ax.text(x_end + 7.2, yc, name, fontsize=FS_SMALL, color=INK, va="center")
            y_bar -= bar_h + 0.9
    # One bracket joins all bars to one shared pile of false-alarm bells on the ground line.
    kw: dict[str, Any] = {"color": GREY_DARK, "linewidth": 0.7, "solid_capstyle": "round"}
    bracket_x = bx - 1.5
    for yc in centres:
        ax.plot([bracket_x, bx - 0.3], [yc, yc], **kw)
    ax.plot([bracket_x, bracket_x], [centres[0], GROUND + 6.4], **kw)
    for dx, dy in [(0.0, 0.0), (2.3, 0.0), (4.6, 0.0), (1.15, 1.9), (3.45, 1.9), (2.3, 3.8)]:
        bell(ax, bracket_x + dx, GROUND + dy, 2.0, GREY)
    ax.text(bracket_x + 6.6, GROUND + 2.6, "same false alarms", fontsize=FS_SMALL, color=INK_SOFT, va="center")
    lo = cmp.ours_1d / max(cmp.ours_3d, cmp.rule_3d)
    hi = cmp.ours_1d / min(cmp.ours_3d, cmp.rule_3d)
    panel_label(ax, 110.0, f"Same false alarms: 1-day\ntriggers find {lo:.1f}–{hi:.0f}× the stops")


def main() -> None:
    """Render the graphical abstract to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    cmp = read_comparison()
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, WIDTH_MM)
    ax.set_ylim(0.0, HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    problem_block(ax)
    arrow(ax, (39.5, 33.0), (44.0, 33.0))
    method_block(ax)
    arrow(ax, (90.3, 33.0), (94.3, 33.0))
    result_block(ax, cmp)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "graphical_abstract.pdf")
    fig.savefig(OUT_DIR / "graphical_abstract.png", dpi=300)
    plt.close(fig)
    print(
        f"recall ours 1-day {cmp.ours_1d:.3f}, ours 3-day {cmp.ours_3d:.3f}, duration rule {cmp.rule_3d:.3f} "
        f"({cmp.n_faults} faults, {cmp.false_per_unit_year:.2f} false/unit-year) -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
