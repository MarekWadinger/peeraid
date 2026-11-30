"""Graphical abstract for the Control Engineering Practice submission.

Draws a 13 cm x 5 cm landscape panel that follows the title and abstract (the operator's alarm budget ->
which monitor finds most at it) entirely with matplotlib shapes; no external or generated images. Panel 1: why (an
operator can check only so many alarms); panel 2: how ours works (the turbine over its peers' median, a held and a
learning baseline, a lasting-loss and an outage alarm, each bell under its event; below, the others' one alarm, open
since the loss, so the outage bell is hollow, as the missed alarm of panel 1); panel 3: what it finds. Panel 3
reads ``results/review28/N1_pooled_recall.csv`` (every method on daily energy, tuned per farm to 2 alarms per
turbine-year, all notifications counted, pooled wind, 293 stops; Table 7, "Daily"): our one-day alarm and the three
rules built for this problem (peer rule, prediction rule of Papatheou, duration rule), one bar each.

Run from the repository root::

    uv run python scripts/graphical_abstract.py

Writes ``paper/figures/graphical_abstract.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
RECALL_CSV = ROOT / "results" / "review28" / "N1_pooled_recall.csv"
BUDGET = "open2.0"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 130.0
HEIGHT_MM = 52.0
Y_LOW = -2.0  # room below for the others' alarm row
MM_PER_INCH = figstyle.MM_PER_INCH

# One meaning per colour: orange = a real fault (and the faulty unit) only; methods are
# told apart by ink vs light grey. Orange and dark ink are both much darker than the
# light grey, so the marks stay apart in greyscale.
ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
ACCENT_LIGHT = "#f1b99f"  # light orange for the hatch, so the numbers on it stay readable
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
OURS = "#3d3c38"
OURS_EDGE = "#2b2a27"
EDGE_LW = 0.4

FS_MAIN = figstyle.FS
FS_SMALL = figstyle.FS_SMALL

ROUND_EDGE = {ACCENT: ACCENT_EDGE, GREY: GREY_EDGE, OURS: OURS_EDGE}

# Shared guidelines (mm) that all three panels snap to.
TOP = 48.5  # top of bell columns, middle header, result title
GROUND = 15.5  # turbine bases, trigger boxes, bell pile
CAPTION_TOP = 9.7


@dataclass(frozen=True)
class Data:
    """Recall of our one-day alarm and the three rules built for this problem, tuned alike to one budget."""

    recall: dict[str, float]  # ours_1d, leloux_pub, papatheou_port, rule_xy (all on daily energy)


def read_data() -> Data:
    """Read the symmetric-tuning recalls."""
    r = pd.read_csv(RECALL_CSV)
    r = r[(r["mode"] == BUDGET) & (r["scope"] == "pooled") & (r["bin"] == "all")].set_index("method")
    return Data({m: float(r.loc[m, "recall_a"]) for m in ("ours_1d", "leloux_pub", "papatheou_port", "rule_xy")})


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


def bell(
    ax: Axes, x: float, y: float, s: float, color: str, z: float = 3.0, alpha: float = 1.0, hollow: bool = False
) -> None:
    """Draw an upright alarm-bell icon of height s (mm), centred on x, bottom at y; hollow = outline only (missed)."""
    dome = [(x + 0.3 * s * math.cos(t), y + 0.62 * s + 0.3 * s * math.sin(t)) for t in np.linspace(math.pi, 0.0, 12)]
    body = [(x - 0.5 * s, y + 0.2 * s), (x - 0.38 * s, y + 0.32 * s), (x - 0.3 * s, y + 0.62 * s)]
    body += dome + [(x + 0.3 * s, y + 0.62 * s), (x + 0.38 * s, y + 0.32 * s), (x + 0.5 * s, y + 0.2 * s)]
    if hollow:
        ax.add_patch(Polygon(body, closed=True, facecolor="white", edgecolor=color, linewidth=0.6, zorder=z))
    else:
        _shape(ax, body, color, z=z, alpha=alpha)
    for cy, r in ((0.1, 0.11), (0.95, 0.07)):
        face, edge = ("white", color) if hollow else (color, "none")
        ax.add_patch(
            Circle((x, y + cy * s), r * s, facecolor=face, edgecolor=edge, linewidth=0.6, zorder=z, alpha=alpha)
        )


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
    """Fleet of identical turbines, each with its history of alarms: few real faults, more false alarms."""
    xs = np.linspace(3.2, 27.2, 5)
    faulty = 3
    h = 6.6
    for i, x in enumerate(xs):
        turbine(ax, float(x), GROUND, h, ACCENT if i == faulty else GREY)
    ax.plot([0.5, 39.0], [GROUND, GROUND], color=GREY, linewidth=0.8, solid_capstyle="round")

    # One upright column of alarm slots per turbine, from just above the rotor to the shared
    # top line; the older rows fade, so the column reads as history. Only some slots ring:
    # 9 false alarms for 3 real faults, the prediction rule's 2.77 false alarms per
    # turbine-year at its published setting (Table 6) against 0.97 recorded stops; of the
    # 3 faults it finds 2 and misses 1, near its recall of 0.62 there.
    y0, step, size = GROUND + 1.5 * h + 1.1, 2.5, 2.0
    n_rows = math.floor((TOP - size - y0) / step) + 1
    fade = {n_rows - 3: 0.75, n_rows - 2: 0.5, n_rows - 1: 0.25}
    real = {(3, 1), (4, 3)}  # (column, row) of the two real faults found
    missed = {(4, 0)}  # the real fault no alarm caught: a hollow orange bell
    false = {(0, 1), (0, 6), (1, 2), (1, 7), (2, 0), (2, 5), (3, 6), (4, 6), (4, 8)}
    for col, x in enumerate(xs):
        for row in range(n_rows):
            if (col, row) in real or (col, row) in false:
                color = ACCENT if (col, row) in real else GREY
                bell(ax, float(x), y0 + row * step, size, color, alpha=fade.get(row, 1.0))
            elif (col, row) in missed:
                bell(ax, float(x), y0 + row * step, size, ACCENT, hollow=True)

    # Direct labels instead of a legend, right of the last column.
    lx = xs[-1] + 2.6
    y_real = y0 + 3 * step + 0.5 * size
    ax.plot([xs[-1] + 1.2, lx - 0.4], [y_real, y_real], color=INK_SOFT, linewidth=0.6)
    ax.text(lx, y_real, "true\nalarm", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.05)
    ax.text(lx, y_real + 6.5, "false\nalarm", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.05)
    y_missed = y0 + 0.5 * size
    ax.plot([xs[-1] + 1.2, lx - 0.4], [y_missed, y_missed], color=INK_SOFT, linewidth=0.6)
    ax.text(lx, y_missed, "missed\nalarm", fontsize=FS_SMALL, color=INK_SOFT, va="center", linespacing=1.05)

    panel_label(ax, 20.0, "An operator can check\nonly so many alarms:\nthe alarm budget")


def _bar(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    face: str,
    edge: str,
    hatch: str | None = None,
    z: float = 2.0,
    hatch_color: str | None = None,
) -> None:
    """Draw one rounded bar segment (mm) with the shared thin outline."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={min(0.5, w / 2)}",
            facecolor=face,
            edgecolor=edge,
            linewidth=EDGE_LW if hatch is None else 0.6,
            hatch=hatch,
            hatchcolor=hatch_color or edge,
            zorder=z,
        )
    )


def monitors_block(ax: Axes, d: Data) -> None:
    """Real faults found by ours and by the three rules built for this problem, one bar each."""
    bx, scale, bar_h = 46.5, 25.0, 3.0
    name_right = 88.5  # right edge of the panel (drawn at x 45-89, shifted into place by main)
    bell(ax, bx - 0.6, TOP - 2.2, 2.2, ACCENT)
    ax.text(bx + 1.1, TOP, "Fault stops found", fontsize=FS_SMALL, color=INK, va="top")
    monitors = [
        ("PeerAID (ours)", d.recall["ours_1d"]),
        ("peer rule\n(Leloux 2014)", d.recall["leloux_pub"]),
        ("prediction rule\n(Papatheou 2015)", d.recall["papatheou_port"]),
        ("duration rule\n(Severiano 2026)", d.recall["rule_xy"]),
    ]
    centres = []
    y_bar = TOP - 7.0
    for i, (name, share) in enumerate(monitors):
        # Real faults found, so orange: ours in full fill, each rule hatched; the share inside the bar.
        if i == 0:
            _bar(ax, bx, y_bar, share * scale, bar_h, ACCENT, ACCENT_EDGE)
        else:
            _bar(ax, bx, y_bar, share * scale, bar_h, "white", ACCENT, hatch="///", hatch_color=ACCENT_LIGHT)
        yc = y_bar + bar_h / 2
        centres.append(yc)
        ax.text(bx + share * scale / 2, yc, f"{share:.0%}", fontsize=FS_SMALL, fontweight="bold",
                color="white" if i == 0 else INK, ha="center", va="center", zorder=4)  # fmt: skip
        # The names right-aligned at the panel's right edge, so four rows fit without crowding.
        ax.text(name_right, yc, name, fontsize=FS_SMALL, color=INK if i == 0 else INK_SOFT, ha="right",
                va="center")  # fmt: skip
        y_bar -= bar_h + 3.0
    # One bracket joins all bars to one shared pile of bells on the ground line: the alarm budget.
    kw: dict[str, Any] = {"color": GREY_DARK, "linewidth": 0.7, "solid_capstyle": "round"}
    bracket_x = bx - 1.5
    for yc in centres:
        ax.plot([bracket_x, bx - 0.3], [yc, yc], **kw)
    ax.plot([bracket_x, bracket_x], [centres[0], GROUND + 6.4], **kw)
    # Ten bells, the alarms of panel 1 (nine false, one true), piled in rows of 4, 3 and 3: the budget counts both.
    for row, n in enumerate((4, 3, 3)):
        for k in range(n):
            true = row == 2 and k == n - 1
            bell(ax, bracket_x + 1.15 * row + 2.3 * k, GROUND + 1.9 * row, 2.0, ACCENT if true else GREY)
    ax.text(bracket_x + 8.9, GROUND + 2.6, "same alarm budget", fontsize=FS_SMALL, color=INK_SOFT, va="center")
    panel_label(ax, 67.0, "Within the same alarm\nbudget, ours finds the\nmost fault stops")


def how_block(ax: Axes) -> None:
    """Ours: the turbine over its peers' median, a held and a learning baseline, two separate alarms."""
    # Key: the turbine over its peers, drawn as a fraction, names the plotted line.
    y_rule = 44.0
    turbine(ax, 49.2, y_rule + 0.6, 2.4, OURS)
    ax.plot([46.0, 52.4], [y_rule, y_rule], color=OURS, linewidth=0.6, solid_capstyle="round")
    for k in range(3):
        turbine(ax, 46.9 + 2.3 * k, y_rule - 4.0, 2.4, GREY)
    ax.plot([53.6, 57.1], [y_rule, y_rule], color=OURS, linewidth=1.0)
    ax.text(57.6, y_rule, "the turbine over\nits peers' median", fontsize=FS_SMALL, color=INK, va="center",
            linespacing=1.05)  # fmt: skip

    # The turbine at its usual share, a lasting loss, a one-day outage. One day is u mm wide.
    u = 1.4
    x0, x1 = 46.0, 68.0
    t_loss, t_out = 50.0, 66.0
    y_use, y_loss, y_out = 36.8, 32.8, 27.8
    xs = [x0, t_loss, t_loss, t_out - u / 2, t_out, t_out + u / 2, x1]
    ys = [y_use, y_use, y_loss, y_loss, y_out, y_loss, y_loss]
    ax.fill_between(xs, ys, [y_use] * len(xs), color=ACCENT_LIGHT, alpha=0.45, linewidth=0, zorder=2)
    # Held baseline stays at the usual share; learning baseline follows the loss down.
    y_learn_end = y_loss + 1.4
    # Colours and styles as in the baselines figure: held (protected) dashed, learning (rolling) solid.
    ax.plot([x0, x1], [y_use, y_use], color=figstyle.BASELINE_COLOR["protected"], linewidth=0.9,
            linestyle=(0, (2.2, 1.2)), zorder=3.1)  # fmt: skip
    ax.plot([x0, t_loss, x1], [y_use, y_use, y_learn_end], color=figstyle.BASELINE_COLOR["rolling"], linewidth=0.8,
            zorder=3.0)  # fmt: skip
    ax.plot(xs, ys, color=OURS, linewidth=1.0, solid_joinstyle="round", zorder=3.2)
    ax.text(x1 + 0.5, y_use, "held", fontsize=FS_SMALL, color=INK, va="center")
    ax.text(x1 + 0.5, y_learn_end, "learning", fontsize=FS_SMALL, color=INK_SOFT, va="center")

    # Each bell under a bracket aligned with its event: the lasting loss, the one outage day.
    y_br, s = 25.4, 2.2
    kw: dict[str, Any] = {"color": GREY_DARK, "linewidth": 0.6, "solid_capstyle": "round"}
    for xa_, xb_, name in ((t_loss, t_loss + 7 * u, "lasting-loss\nalert"),
                           (t_out - u / 2, t_out + u / 2, "outage\nalarm")):  # fmt: skip
        ax.plot([xa_, xa_, xb_, xb_], [y_br + 0.8, y_br, y_br, y_br + 0.8], **kw)
        xc = (xa_ + xb_) / 2
        bell(ax, xc, y_br - 0.6 - s, s, ACCENT)
        ax.text(xc, y_br - 1.2 - s, name, fontsize=FS_SMALL, color=INK, ha="center", va="top", linespacing=1.0)
    # Others: one alarm, open since the loss and still open on the outage day, so the outage rings nothing.
    y2 = 15.4
    ax.plot([t_loss, t_loss, x1], [y2 + 0.8, y2, y2], **kw)
    bell(ax, t_loss + 3.5 * u, y2 - 0.6 - s, s, ACCENT)
    bell(ax, t_out, y2 - 0.6 - s, s, ACCENT, hollow=True)
    ax.text(x1 + 0.5, y2 - 0.6 - s / 2, "others:\none alarm", fontsize=FS_SMALL, color=INK_SOFT, va="center",
            linespacing=1.0)  # fmt: skip
    panel_label(ax, 62.0, "Alarm and alert with own\nbaselines, so a loss\ncannot hide an outage")


def main() -> None:
    """Render the graphical abstract to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "hatch.linewidth": 0.35,
            "svg.fonttype": "none",
        }
    )
    figstyle.apply()
    d = read_data()
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, WIDTH_MM)
    ax.set_ylim(Y_LOW, Y_LOW + HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    problem_block(ax)
    arrow(ax, (39.5, 33.0), (44.0, 33.0))
    how_block(ax)
    arrow(ax, (79.2, 33.0), (83.6, 33.0))
    # The bars are drawn at x 45-89; an overlaid axes shifted by 40.5 mm places them as panel 3.
    shifted = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    shifted.set_xlim(-40.5, WIDTH_MM - 40.5)
    shifted.set_ylim(Y_LOW, Y_LOW + HEIGHT_MM)
    shifted.set_aspect("equal")
    shifted.axis("off")
    monitors_block(shifted, d)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "graphical_abstract.pdf")
    fig.savefig(OUT_DIR / "graphical_abstract.png", dpi=300)
    plt.close(fig)
    print(f"recall at {BUDGET}: {d.recall}")


if __name__ == "__main__":
    main()
