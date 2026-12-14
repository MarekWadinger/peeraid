"""Signal-flow block diagram of the fleet peer monitor (double-column figure).

Left to right: a unit's daily energy and its peer group give the peer median and the peer deficit
``d = E_i / m - 1``; a low-energy gate on the peer median marks invalid days. The deficit feeds three alarm types
(outage, lasting loss, slow loss); the instrument diagnostic alarm is fed by whether the unit and its peers report.
Outage and lasting-loss alarms pass fleet-wide folding; each output ends in an operator action. The peer-deficit block
gives the two baselined deficits of the paper's Eq. (2); the outage-alarm and lasting-loss-alert boxes give when each
becomes active and returns to normal, the monthly-report and diagnostic-alarm boxes when they fire. Monthly report,
diagnostic alarm and folding are drawn muted (grey, dashed).
Rules follow ``src/anomalydetection/simple_rule.py``, ``src/anomalydetection/alarm_types.py`` and
``research/results/FINAL_EXPERIMENT.md``.

Drawn entirely with matplotlib patches; palette and font sizes from ``scripts/graphical_abstract.py``.

Run from the repository root::

    uv run python scripts/fig_method_diagram.py

Writes ``paper/figures/method_diagram.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
from graphical_abstract import (
    EDGE_LW,
    FS_MAIN,
    FS_SMALL,
    GREY_DARK,
    GREY_EDGE,
    INK,
    INK_SOFT,
    arrow,
)
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 137.0  # drawing units (mm); the figure is printed at \textwidth, so 1 unit = TEXT_MM / WIDTH_MM mm
HEIGHT_MM = 72.0
SCALE = figstyle.TEXT_MM / WIDTH_MM

# PeerAID's blocks in its colour across the paper (Okabe-Ito blue), a light tint so the text stays black on it.
# Blue against grey also holds for red-green colour-weak readers, unlike the orange tint it replaces.
OURS_EDGE = figstyle.METHOD_COLOR["peeraid"]
OURS_TINT = "#e0eef6"  # 12 % of OURS_EDGE on white
GREY_TINT = "#ecebe7"  # light grey for inputs and operator actions
LINE_MM = 3.15  # baseline-to-baseline distance of 7-7.5 pt text in mm
LW = 0.7

# Columns (mm): inputs, peer median, peer deficit, alarm types, fleet-wide folding, operator actions.
X_IN = (0.5, 17.5)
X_MED = (21.0, 40.0)
X_DEF = (43.5, 63.5)
X_TYPE = (69.0, 103.0)
X_FOLD = (106.0, 121.0)
X_ACT = (124.0, 136.5)

# Row centres and heights (mm) of the alarm types.
Y_OUT, Y_LAST, Y_SLOW, Y_DATA = 58.0, 44.0, 30.5, 13.0
H_TYPE = 12.0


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
    muted: bool = False,
) -> None:
    """Rounded block centred on yc with a bold title and body lines (top-down, 7 pt).

    ``ours`` blocks are blue-tinted; ``muted`` blocks (secondary parts of our method) are drawn in grey with a
    dashed edge and soft text, so they recede behind the outage and lasting-loss types.
    """
    x0, x1 = x
    face, edge = (
        (OURS_TINT, OURS_EDGE)
        if ours and not muted
        else ("white", GREY_EDGE)
        if muted
        else (
            GREY_TINT,
            GREY_EDGE,
        )
    )
    dashed = dashed or muted
    ours = ours and not muted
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
            color=INK_SOFT if muted else INK if bold or ours else INK_SOFT,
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
    """Draw the whole diagram in mm coordinates. Rules in full are in the paper's alarm-type table."""
    header(ax, X_IN, "inputs")
    header(ax, (X_MED[0], X_DEF[1]), "peer comparison")
    header(ax, X_TYPE, "alarms and alerts")
    header(ax, X_FOLD, "folding")
    header(ax, X_ACT, "action")

    # Inputs -> peer median -> peer deficit; the low-energy gate marks invalid days.
    block(ax, X_IN, Y_OUT, 9.0, None, ["unit energy", r"$E_i(k)$"], ours=False, align="center")
    block(ax, X_IN, Y_LAST, 9.0, None, ["peer group", r"$G_i$"], ours=False, align="center")
    block(ax, X_MED, Y_LAST, 9.0, "peer median", [r"$m(k)$ of $G_i$"], ours=True, align="center")
    def_y0, def_y1 = Y_LAST - 4.5, Y_OUT + 4.5
    block(
        ax,
        X_DEF,
        (def_y0 + def_y1) / 2,
        def_y1 - def_y0,
        "peer deficit",
        [
            r"$d = E_i / m - 1$",
            r"$x^{\mathrm{roll}} = d - b^{\mathrm{roll}}$",
            r"$x^{\mathrm{prot}} = d - b^{\mathrm{prot}}$",
            r"$b$: 90-day median",
        ],
        ours=True,
        align="center",
    )
    link(ax, (X_IN[1], Y_OUT), (X_DEF[0], Y_OUT))
    link(ax, (X_IN[1], Y_LAST), (X_MED[0], Y_LAST))
    link(ax, (X_MED[1], Y_LAST), (X_DEF[0], Y_LAST))
    block(ax, X_MED, Y_SLOW, 12.5, "low-energy\ngate", ["dark fleet day:", "invalid"], ours=True, align="center")
    med_xc = (X_MED[0] + X_MED[1]) / 2
    link(ax, (med_xc, Y_LAST - 4.5), (med_xc, Y_SLOW + 6.25))

    # Deficit bus to the three deficit-based types; dashed valid-day flag from the gate.
    bus_x = (X_DEF[1] + X_TYPE[0]) / 2
    y_mid = (Y_OUT + Y_LAST) / 2
    line(ax, [X_DEF[1], bus_x], [y_mid, y_mid])
    line(ax, [bus_x, bus_x], [Y_SLOW, Y_OUT])
    ax.plot([bus_x], [y_mid], "o", ms=2.0, color=GREY_DARK, zorder=0.6)
    for y in (Y_OUT, Y_LAST, Y_SLOW):
        link(ax, (bus_x, y), (X_TYPE[0], y))
    ax.plot(
        [X_MED[1], bus_x - 1.0], [Y_SLOW - 4.5, Y_SLOW - 4.5], color=GREY_DARK, lw=LW, ls=(0, (2.0, 1.4)), zorder=0.5
    )
    ax.text(
        (X_MED[1] + bus_x) / 2,
        Y_SLOW - 5.3,
        "valid days only",
        ha="center",
        va="top",
        fontsize=FS_SMALL,
        color=INK_SOFT,
    )

    # Instrument diagnostic alarm: fed by whether the unit's and its peers' data arrived, not by d.
    block(ax, X_IN, Y_DATA, 12.0, None, ["data arrival", "of unit", "and peers"], ours=False, align="center")
    link(ax, (X_IN[1], Y_DATA), (X_TYPE[0], Y_DATA))

    types = (
        (
            Y_OUT,
            "(a) Outage alarm",
            [r"one valid day with $x^{\mathrm{roll}} < -0.5$", "returns to normal when above"],
            False,
        ),
        (
            Y_LAST,
            "(b) Lasting-loss alert",
            [r"7-day median of $x^{\mathrm{prot}} < -0.05$", "returns to normal at \u22120.025"],
            False,
        ),
        (Y_SLOW, "(c) Monthly report", ["> 3\u2009% below its history"], True),
        (
            Y_DATA,
            "(d) Instrument\ndiagnostic alarm",
            ["missing 2 or more days", "while at least half of", "its peers report"],
            True,
        ),
    )
    for y, title, body, muted in types:
        h = H_TYPE if y != Y_DATA else 18.0
        block(ax, X_TYPE, y, h, title, body, ours=True, muted=muted)

    # Fleet-wide folding of outage and lasting-loss alarms; a group event goes to a site-wide check.
    fold_y0, fold_y1 = Y_LAST - H_TYPE / 2, Y_OUT + H_TYPE / 2
    block(
        ax,
        X_FOLD,
        (fold_y0 + fold_y1) / 2,
        fold_y1 - fold_y0,
        "fleet-wide",
        [r"$\geq 30\,\%$ of", "group on", "one day:", "one group", "event"],
        ours=True,
        muted=True,
        align="center",
    )
    for y in (Y_OUT, Y_LAST):
        link(ax, (X_TYPE[1], y), (X_FOLD[0], y))
        link(ax, (X_FOLD[1], y), (X_ACT[0], y))

    act: dict[str, Any] = {"ours": False, "align": "center"}
    block(ax, X_ACT, Y_OUT, 9.0, None, ["dispatch", "(days)"], **act)
    block(ax, X_ACT, Y_LAST, 9.0, None, ["plan repair", "(weeks)"], **act)
    block(ax, X_ACT, Y_SLOW, 9.0, None, ["plan", "cleaning"], **act)
    block(ax, X_ACT, Y_DATA, 9.0, None, ["check", "data link"], **act)
    for y in (Y_SLOW, Y_DATA):
        link(ax, (X_TYPE[1], y), (X_ACT[0], y))


def main() -> None:
    """Render the method diagram to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figstyle.apply()
    mm = SCALE / figstyle.MM_PER_INCH
    fig = plt.figure(figsize=(WIDTH_MM * mm, HEIGHT_MM * mm))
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
