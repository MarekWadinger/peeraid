"""Graphical abstract for the Control Engineering Practice submission.

Draws a 13 cm x 5 cm landscape panel (problem -> method -> result) entirely with
matplotlib shapes; no external or generated images. The result block reads the
matched-false-alarm recall of our outage-type alarm and of the established
duration rule from ``results/split_baselines/wind.csv``.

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
CSV = ROOT / "results" / "split_baselines" / "wind.csv"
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
TOP = 48.5  # top of bell columns, "unit" label, alarm boxes, result title
GROUND = 15.5  # turbine bases, peer turbines, lower alarm box, bell pile
CAPTION_TOP = 10.5


@dataclass(frozen=True)
class Comparison:
    """Matched-operating-point comparison read from the results table."""

    recall_ours: float
    recall_rule: float
    false_per_unit_year: float


def read_comparison(path: Path = CSV) -> Comparison:
    """Return the pooled wind recall of ours vs the duration rule at matched false alarms."""
    df = pd.read_csv(path)
    sel = df[
        (df["variant"] == "D_split") & (df["mode"] == "matched") & (df["scope"] == "pooled") & (df["vs"] == "rule_xy")
    ].set_index("method")
    ours = sel.loc["ours_outage_type"]
    rule = sel.loc["rule_xy"]
    if not math.isclose(ours["fa_per_unit_year"], rule["fa_per_unit_year"], rel_tol=1e-9):
        msg = "false-alarm rates differ; the comparison is not at a matched operating point"
        raise ValueError(msg)
    return Comparison(
        recall_ours=float(ours["recall"]),
        recall_rule=float(rule["recall"]),
        false_per_unit_year=float(ours["fa_per_unit_year"]),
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


def _alarm_box(ax: Axes, x0: float, x1: float, y0: float, y1: float, name: str, caption: str, step: bool) -> None:
    """One alarm channel: name, sparkline vs dashed baseline, caption."""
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
    ax.text(x0 + 1.5, y1 - 1.1, name, ha="left", va="top", fontsize=FS_MAIN, fontweight="bold", color=INK)
    ax.text(x0 + 1.5, y0 + 0.9, caption, ha="left", va="bottom", fontsize=FS_SMALL, color=INK_SOFT)
    t = np.linspace(0.0, 1.0, 240)
    sx = x0 + 1.5 + t * (x1 - x0 - 3.0)
    top = y1 - 5.6
    wiggle = 0.6 + 0.15 * np.sin(2 * np.pi * 6.0 * t)
    if step:
        line = np.where(t < 0.42, top + wiggle, top - 3.4 + wiggle)
    else:
        spike = np.clip(1.0 - np.abs(t - 0.55) / 0.05, 0.0, 1.0)
        line = top + wiggle - 4.4 * spike
    ax.plot([sx[0], sx[-1]], [top, top], color=GREY_DARK, linewidth=0.9, linestyle=(0, (2.2, 1.6)))
    ax.plot(sx, line, color=ACCENT, linewidth=1.3, solid_capstyle="round", solid_joinstyle="round")


def method_block(ax: Axes) -> None:
    """A unit judged against its same-day peers, feeding two decoupled alarm channels."""
    uh = 8.0
    ux, ubase = 53.8, TOP - 3.0 - 1.5 * uh
    turbine(ax, ux, ubase, uh, ACCENT)
    ax.text(ux, TOP, "unit", ha="center", va="top", fontsize=FS_SMALL, color=INK_SOFT)

    peers = np.linspace(46.6, 61.0, 5)
    ph = 4.0
    for x in peers:
        turbine(ax, float(x), GROUND, ph, GREY)
    ax.plot([peers[0] - 2.0, peers[-1] + 2.0], [GROUND, GROUND], color=GREY, linewidth=0.8, solid_capstyle="round")
    bracket_y = GROUND + 1.5 * ph + 2.3
    kw: dict[str, Any] = {"color": GREY_DARK, "linewidth": 0.7, "solid_capstyle": "round"}
    ax.plot([ux, ux], [ubase, bracket_y], **kw)
    ax.plot([peers[0], peers[-1]], [bracket_y, bracket_y], **kw)
    for x in peers:
        ax.plot([x, x], [bracket_y, bracket_y - 1.2], **kw)
    ax.text(ux, GROUND - 0.6, "peers", ha="center", va="top", fontsize=FS_SMALL, color=INK_SOFT)

    fork_x, box_x0, box_x1 = 63.6, 65.6, 89.0
    box_h = (TOP - GROUND - 3.5) / 2  # two boxes span GROUND..TOP with a 3.5 mm gap
    top_c, bot_c = TOP - box_h / 2, GROUND + box_h / 2
    ax.plot([ux + 0.6, fork_x], [ubase + 1.0, ubase + 1.0], **kw)
    ax.plot([fork_x, fork_x], [bot_c, top_c], **kw)
    arrow(ax, (fork_x, top_c), (box_x0, top_c), lw=0.7, head=3.0)
    arrow(ax, (fork_x, bot_c), (box_x0, bot_c), lw=0.7, head=3.0)
    _alarm_box(ax, box_x0, box_x1, TOP - box_h, TOP, "Outage", "rolling baseline", step=False)
    _alarm_box(ax, box_x0, box_x1, GROUND, GROUND + box_h, "Lasting loss", "protected baseline", step=True)

    panel_label(ax, 67.0, "Decoupled alarms,\neach against its peers")


def result_block(ax: Axes, cmp: Comparison) -> None:
    """Real faults found by ours vs the duration rule, both over one shared pile of false alarms."""
    bx = 97.0
    scale = 24.0
    # Orange marks real faults only: a small orange bell keys the title; bars are coloured by method.
    bell(ax, bx - 0.6, TOP - 2.2, 2.2, ACCENT)
    ax.text(bx + 1.1, TOP, "Real faults found", fontsize=FS_SMALL, color=INK, va="top")
    rows = [("Ours", cmp.recall_ours, OURS, 43.4), ("Duration rule", cmp.recall_rule, GREY, 35.4)]
    bar_h = 3.2
    bracket_x = bx - 1.5
    centres = []
    for name, value, color, y_name in rows:
        ax.text(bx, y_name, name, fontsize=FS_SMALL, color=INK, va="center")
        y_bar = y_name - 2.0 - bar_h
        centres.append(y_bar + bar_h / 2)
        ax.add_patch(
            FancyBboxPatch(
                (bx, y_bar),
                value * scale,
                bar_h,
                boxstyle="round,pad=0,rounding_size=0.6",
                facecolor=color,
                edgecolor=ROUND_EDGE[color],
                linewidth=EDGE_LW,
            )
        )
        ax.text(
            bx + value * scale + 1.0,
            y_bar + bar_h / 2,
            f"{value:.0%}",
            fontsize=FS_MAIN,
            fontweight="bold",
            color=INK,
            va="center",
        )
    # One bracket joins both bars to one shared pile of false-alarm bells on the ground line.
    kw: dict[str, Any] = {"color": GREY_DARK, "linewidth": 0.7, "solid_capstyle": "round"}
    pile = [(0.0, 0.0), (2.3, 0.0), (4.6, 0.0), (1.15, 1.9), (3.45, 1.9), (2.3, 3.8)]
    for yc in centres:
        ax.plot([bracket_x, bx - 0.3], [yc, yc], **kw)
    ax.plot([bracket_x, bracket_x], [centres[0], GROUND + 6.4], **kw)
    for dx, dy in pile:
        bell(ax, bracket_x + dx, GROUND + dy, 2.0, GREY)
    ax.text(bracket_x + 6.6, GROUND + 2.6, "same false alarms", fontsize=FS_SMALL, color=INK_SOFT, va="center")
    ratio = cmp.recall_ours / cmp.recall_rule
    panel_label(ax, 111.0, f"Same false alarms,\n~{ratio:.0f}\u00d7 real faults found")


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
        f"ours recall {cmp.recall_ours:.3f}, duration rule recall {cmp.recall_rule:.3f}, "
        f"{cmp.false_per_unit_year:.2f} false/unit-year -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
