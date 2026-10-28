"""Signal-flow block diagram of the fleet peer monitor (double-column figure).

Left to right: a unit's daily energy and its peer group give the peer median and the peer deficit
``d = E_i / m - 1`` (low-energy gate: invalid days hold every alarm state). The deficit branches into four alarm
types (outage, lasting loss, slow loss, data problem); outage and lasting-loss alarms pass the fleet-wide folding
box; each output ends in an operator action. Rules and thresholds follow ``research/ALARM_TYPES.md``,
``src/anomalydetection/simple_rule.py`` and ``research/results/FINAL_EXPERIMENT.md`` (sections b, c; option A:
rolling baseline for the outage type, protected baseline for the lasting-loss type).

Drawn entirely with matplotlib patches; palette and font sizes from ``scripts/graphical_abstract.py``.

Run from the repository root::

    uv run python scripts/fig_method_diagram.py

Writes ``paper/figures/method_diagram.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from graphical_abstract import (
    ACCENT_EDGE,
    EDGE_LW,
    FS_MAIN,
    FS_SMALL,
    GREY_DARK,
    GREY_EDGE,
    INK,
    INK_SOFT,
    MM_PER_INCH,
    arrow,
)
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 190.0
HEIGHT_MM = 87.0

ACCENT_TINT = "#fbe8df"  # light tint of ACCENT for our method's blocks (text stays black on it)
GREY_TINT = "#ecebe7"  # light grey for inputs and operator actions
LINE_MM = 3.15  # baseline-to-baseline distance of 7-7.5 pt text in mm
LW = 0.7

# Columns (mm): inputs, peer median, peer deficit, alarm types, fleet-wide folding, operator actions.
X_IN = (2.0, 22.0)
X_MED = (26.0, 50.0)
X_DEF = (54.0, 80.0)
X_TYPE = (85.0, 138.0)
X_FOLD = (142.0, 162.0)
X_ACT = (166.0, 189.0)

# Row centres (mm) of the alarm types and of the group-event action between them.
Y_OUT, Y_LAST, Y_GROUP, Y_SLOW, Y_DATA = 74.0, 56.5, 41.75, 27.0, 10.5
TYPE_H = 14.5


def block(
    ax: Axes,
    x: tuple[float, float],
    yc: float,
    h: float,
    title: str | None,
    lines: list[str],
    ours: bool,
    align: str = "left",
    dashed: bool = False,
) -> None:
    """Rounded block centred on yc with a bold title and body lines (top-down, 7 pt)."""
    x0, x1 = x
    face, edge = (ACCENT_TINT, ACCENT_EDGE) if ours else (GREY_TINT, GREY_EDGE)
    ax.add_patch(
        FancyBboxPatch(
            (x0, yc - h / 2),
            x1 - x0,
            h,
            boxstyle="round,pad=0,rounding_size=1.0",
            facecolor=face,
            edgecolor=edge,
            linewidth=0.8 if ours else EDGE_LW + 0.2,
            linestyle=(0, (2.0, 1.4)) if dashed else "-",
            zorder=1.0,
        )
    )
    rows: list[tuple[str, bool]] = [(t, True) for t in (title.split("\n") if title else [])]
    rows += [(s, False) for s in lines]
    n = len(rows)
    top = yc + (n - 1) * LINE_MM / 2
    tx = x0 + 1.4 if align == "left" else (x0 + x1) / 2
    for k, (text, bold) in enumerate(rows):
        ax.text(
            tx,
            top - k * LINE_MM,
            text,
            ha=align,
            va="center",
            fontsize=FS_MAIN if bold else FS_SMALL,
            fontweight="bold" if bold else "normal",
            color=INK if bold else INK_SOFT if not ours else INK,
            zorder=3.0,
        )


def line(ax: Axes, xs: list[float], ys: list[float]) -> None:
    """Plain connector polyline (no head)."""
    ax.plot(xs, ys, color=GREY_DARK, linewidth=LW, solid_capstyle="butt", solid_joinstyle="miter", zorder=0.5)


def link(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Thin arrow between blocks."""
    arrow(ax, start, end, lw=LW, head=3.0)


def header(ax: Axes, x: tuple[float, float], text: str) -> None:
    """Column header above a column (grey, not a title)."""
    ax.text((x[0] + x[1]) / 2, HEIGHT_MM - 2.2, text, ha="center", va="center", fontsize=FS_SMALL, color=INK_SOFT)


def draw(ax: Axes) -> None:
    """Draw the whole diagram in mm coordinates."""
    header(ax, X_IN, "inputs")
    header(ax, (X_MED[0], X_DEF[1]), "peer comparison")
    header(ax, X_TYPE, "alarm types (state per unit and type)")
    header(ax, X_FOLD, "folding")
    header(ax, X_ACT, "operator action")

    # Inputs -> peer median -> peer deficit.
    y_e, y_g = 64.0, 40.0
    block(ax, X_IN, y_e, 11.0, None, [r"$E_i(t)$", "unit daily", "energy"], ours=False, align="center")
    block(ax, X_IN, y_g, 11.0, None, ["peer group", r"$G(i)$", r"(e.g. one farm)"], ours=False, align="center")
    block(
        ax,
        X_MED,
        y_g,
        11.0,
        "peer median",
        [r"$m(t) = \mathrm{med}_{j \in G(i)}\, E_j(t)$", "(unit $i$ included)"],
        ours=True,
        align="center",
    )
    def_y0, def_y1 = 31.5, 72.0
    block(
        ax,
        X_DEF,
        (def_y0 + def_y1) / 2,
        def_y1 - def_y0,
        None,
        [],
        ours=True,
    )
    xc = (X_DEF[0] + X_DEF[1]) / 2
    ax.text(xc, 68.4, "peer deficit", ha="center", va="center", fontsize=FS_MAIN, fontweight="bold", color=INK)
    ax.text(xc, 64.0, r"$d = E_i / m - 1$", ha="center", va="center", fontsize=FS_MAIN, color=INK)
    ax.plot([X_DEF[0] + 1.5, X_DEF[1] - 1.5], [60.0, 60.0], color=ACCENT_EDGE, lw=0.5, ls=(0, (2.0, 1.4)))
    gate = [
        "low-energy gate:",
        "fleet-median energy",
        "in the bottom 10 %",
        "of its trailing 30",
        "days, or no data",
        r"$\rightarrow$ day invalid;",
        "invalid days hold",
        "every alarm state",
    ]
    for k, s in enumerate(gate):
        ax.text(
            X_DEF[0] + 1.4,
            56.4 - k * LINE_MM,
            s,
            ha="left",
            va="center",
            fontsize=FS_SMALL,
            color=INK,
            fontweight="bold" if k == 0 else "normal",
        )
    link(ax, (X_IN[1], y_e), (X_DEF[0], y_e))
    link(ax, (X_IN[1], y_g), (X_MED[0], y_g))
    link(ax, (X_MED[1], y_g), (X_DEF[0], y_g))

    # Branch bus from the deficit to the four alarm types.
    bus_x = (X_DEF[1] + X_TYPE[0]) / 2
    y_out_def = 51.0
    line(ax, [X_DEF[1], bus_x], [y_out_def, y_out_def])
    line(ax, [bus_x, bus_x], [Y_DATA, Y_OUT])
    ax.plot([bus_x], [y_out_def], "o", ms=2.0, color=GREY_DARK, zorder=0.6)
    for y in (Y_OUT, Y_LAST, Y_SLOW, Y_DATA):
        link(ax, (bus_x, y), (X_TYPE[0], y))

    block(
        ax,
        X_TYPE,
        Y_OUT,
        TYPE_H,
        "(a) Outage",
        [
            r"$x = d - b_{\mathrm{roll}} < -0.5$ on one valid day",
            r"$b_{\mathrm{roll}}$: rolling median of $d$, last 90 valid days",
        ],
        ours=True,
    )
    block(
        ax,
        X_TYPE,
        Y_LAST,
        TYPE_H,
        "(b) Lasting loss",
        [
            r"7-valid-day median of $x = d - b_{\mathrm{prot}} < -0.05$",
            r"$b_{\mathrm{prot}}$: median of $d$, last 90 valid days",
            "without an open alarm (protected)",
        ],
        ours=True,
    )
    block(
        ax,
        X_TYPE,
        Y_SLOW,
        TYPE_H,
        "(c) Slow loss",
        [
            r"monthly: 30-day median of $d$ minus",
            r"history-year median of $d < -3\,\%$",
            "report line, not an alarm",
        ],
        ours=True,
    )
    block(
        ax,
        X_TYPE,
        Y_DATA,
        TYPE_H,
        "(d) Data problem",
        [
            r"unit missing on $\geq 2$ consecutive days",
            r"while $\geq 50\,\%$ of its peers report",
        ],
        ours=True,
    )

    # Fleet-wide folding of outage and lasting-loss alarms.
    fold_y0, fold_y1 = Y_LAST - TYPE_H / 2, Y_OUT + TYPE_H / 2
    block(
        ax,
        X_FOLD,
        (fold_y0 + fold_y1) / 2,
        fold_y1 - fold_y0,
        "fleet-wide\nevent",
        [
            r"$\geq 30\,\%$ of $G(i)$",
            "open (a) or (b)",
            "on one day",
            r"$\rightarrow$ one group",
            "event; else",
            "unit alarms",
            "pass",
        ],
        ours=True,
        align="center",
    )
    for y in (Y_OUT, Y_LAST):
        link(ax, (X_TYPE[1], y), (X_FOLD[0], y))

    # Operator actions.
    act: dict[str, Any] = {"ours": False, "align": "center"}
    block(ax, X_ACT, Y_OUT, 9.0, None, ["dispatch", "(days)"], **act)
    block(ax, X_ACT, Y_LAST, 9.0, None, ["plan repair", "(weeks)"], **act)
    block(ax, X_ACT, Y_GROUP, 9.0, None, ["investigate", "site-wide cause"], **act)
    block(ax, X_ACT, Y_SLOW, 11.0, None, ["plan cleaning or", "maintenance", "(monthly report)"], **act)
    block(ax, X_ACT, Y_DATA, 9.0, None, ["check data link"], **act)

    for y in (Y_OUT, Y_LAST):
        link(ax, (X_FOLD[1], y), (X_ACT[0], y))
    fold_xc = (X_FOLD[0] + X_FOLD[1]) / 2
    line(ax, [fold_xc, fold_xc], [fold_y0, Y_GROUP])
    link(ax, (fold_xc, Y_GROUP), (X_ACT[0], Y_GROUP))
    ax.text(fold_xc - 1.0, Y_GROUP + 0.9, "group event", ha="right", va="bottom", fontsize=FS_SMALL, color=INK_SOFT)
    for y in (Y_SLOW, Y_DATA):
        link(ax, (X_TYPE[1], y), (X_ACT[0], y))


def main() -> None:
    """Render the method diagram to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, WIDTH_MM)
    ax.set_ylim(0.0, HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    draw(ax)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "method_diagram.pdf")
    fig.savefig(OUT_DIR / "method_diagram.png", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'method_diagram.pdf'} and .png")


if __name__ == "__main__":
    main()
