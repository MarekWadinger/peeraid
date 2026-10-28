"""Signal-flow block diagram of the fleet peer monitor (double-column figure).

Left to right: a unit's daily energy and its peer group give the peer median and the peer deficit
``d = E_i / m - 1``. A separate low-energy gate on the peer median marks invalid days, which hold every alarm state.
The deficit feeds three alarm types (outage, lasting loss, slow loss); the data-problem type is fed by the reporting
status of the unit and its peers, not by d. Outage and lasting-loss alarms pass the fleet-wide folding box; each
output ends in an operator action. Each type's box states its opening and closing rule. Slow loss, data problem and
folding are drawn muted (grey, dashed) so the two main types stand out. Rules and thresholds follow
``research/ALARM_TYPES.md``, ``src/anomalydetection/simple_rule.py``, ``src/anomalydetection/alarm_types.py`` and
``research/results/FINAL_EXPERIMENT.md`` (sections b, c: rolling baseline for the outage type, protected baseline
for the lasting-loss type).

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
X_IN = (7.0, 25.0)
X_MED = (29.0, 52.0)
X_DEF = (56.0, 80.0)
X_TYPE = (85.0, 138.0)
X_FOLD = (142.0, 162.0)
X_ACT = (166.0, 189.0)
X_LEFT_BUS = 3.5  # left bus carrying the reporting status of the unit and its peers to the data-problem type

# Row centres and heights (mm) of the alarm types and of the group-event action between them.
Y_OUT, Y_LAST, Y_GROUP, Y_SLOW, Y_DATA = 72.5, 52.5, 38.0, 26.0, 9.5
H_OUT, H_LAST, H_SLOW, H_DATA = 15.5, 18.5, 14.0, 15.0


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

    ``ours`` blocks are orange-tinted; ``muted`` blocks (secondary parts of our method) are drawn in grey with a
    dashed edge and soft text, so they recede behind the outage and lasting-loss types.
    """
    x0, x1 = x
    face, edge = (
        (ACCENT_TINT, ACCENT_EDGE)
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
    """Draw the whole diagram in mm coordinates."""
    header(ax, (X_IN[0] - 4.0, X_IN[1]), "inputs")
    header(ax, (X_MED[0], X_DEF[1]), "peer comparison")
    header(ax, X_TYPE, "alarm types (state per unit and type)")
    header(ax, X_FOLD, "folding")
    header(ax, X_ACT, "operator action")

    # Inputs -> peer median -> peer deficit.
    y_e, y_g = 72.5, 55.0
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
    def_y0, def_y1 = 50.0, 77.0
    block(ax, X_DEF, (def_y0 + def_y1) / 2, def_y1 - def_y0, None, [], ours=True)
    xc = (X_DEF[0] + X_DEF[1]) / 2
    ax.text(xc, 66.0, "peer deficit", ha="center", va="center", fontsize=FS_MAIN, fontweight="bold", color=INK)
    ax.text(xc, 61.5, r"$d = E_i / m - 1$", ha="center", va="center", fontsize=FS_MAIN, color=INK)
    link(ax, (X_IN[1], y_e), (X_DEF[0], y_e))
    link(ax, (X_IN[1], y_g), (X_MED[0], y_g))
    link(ax, (X_MED[1], y_g), (X_DEF[0], y_g))

    # Low-energy gate: its own block, fed by the peer (fleet) median; it holds the state of every type.
    gate_x, gate_y, gate_h = (X_MED[0], 75.0), 37.0, 15.0
    block(
        ax,
        gate_x,
        gate_y,
        gate_h,
        "low-energy gate",
        [
            "fleet-median energy in the bottom 10 %",
            r"of its trailing 30 days $\rightarrow$ day invalid,",
            "all states held",
        ],
        ours=True,
    )
    med_xc = (X_MED[0] + X_MED[1]) / 2
    link(ax, (med_xc, y_g - 5.5), (med_xc, gate_y + gate_h / 2))

    # Deficit bus to the three deficit-based types; dashed valid-day flag from the gate.
    bus_x = (X_DEF[1] + X_TYPE[0]) / 2
    y_def_out = 63.5
    line(ax, [X_DEF[1], bus_x], [y_def_out, y_def_out])
    line(ax, [bus_x, bus_x], [Y_SLOW, Y_OUT])
    ax.plot([bus_x], [y_def_out], "o", ms=2.0, color=GREY_DARK, zorder=0.6)
    ax.text(X_DEF[1] + 0.4, y_def_out + 0.8, r"$d$", ha="left", va="bottom", fontsize=FS_SMALL, color=INK_SOFT)
    for y in (Y_OUT, Y_LAST, Y_SLOW):
        link(ax, (bus_x, y), (X_TYPE[0], y))
    ax.plot([gate_x[1], bus_x], [gate_y, gate_y], color=GREY_DARK, lw=LW, ls=(0, (2.0, 1.4)), zorder=0.5)
    ax.plot([bus_x], [gate_y], "o", ms=2.0, color=GREY_DARK, zorder=0.6)
    ax.text((gate_x[1] + bus_x) / 2, gate_y + 0.8, "valid", ha="center", va="bottom", fontsize=FS_SMALL, color=INK_SOFT)

    # Data problem: fed by the reporting status of the unit and its peers (left bus), not by d.
    line(ax, [X_IN[0], X_LEFT_BUS, X_LEFT_BUS], [y_e, y_e, Y_DATA])
    line(ax, [X_IN[0], X_LEFT_BUS], [y_g, y_g])
    ax.plot([X_LEFT_BUS], [y_g], "o", ms=2.0, color=GREY_DARK, zorder=0.6)
    link(ax, (X_LEFT_BUS, Y_DATA), (X_TYPE[0], Y_DATA))
    ax.text(
        X_LEFT_BUS + 2.0,
        Y_DATA + 0.9,
        r"does $E_i(t)$ report?  how many peers report?",
        ha="left",
        va="bottom",
        fontsize=FS_SMALL,
        color=INK_SOFT,
    )

    block(
        ax,
        X_TYPE,
        Y_OUT,
        H_OUT,
        "(a) Outage",
        [
            r"opens: $x = d - b_{\mathrm{roll}} < -0.5$ on one valid day",
            r"closes: first valid day with $x \geq$−0.5",
            r"$b_{\mathrm{roll}}$: rolling median of $d$, last 90 valid days",
        ],
        ours=True,
    )
    block(
        ax,
        X_TYPE,
        Y_LAST,
        H_LAST,
        "(b) Lasting loss",
        [
            r"opens: 7-valid-day median of $x < -0.05$",
            r"closes: that 7-day median $\geq$−0.025",
            r"$x = d - b_{\mathrm{prot}}$;  $b_{\mathrm{prot}}$: median of $d$ over the",
            "last 90 valid days without an open alarm",
        ],
        ours=True,
    )
    block(
        ax,
        X_TYPE,
        Y_SLOW,
        H_SLOW,
        "(c) Slow loss",
        [
            r"monthly: 30-day median of $d$ minus",
            r"history-year median of $d < -0.03$",
            "report line, not an alarm",
        ],
        ours=True,
        muted=True,
    )
    block(
        ax,
        X_TYPE,
        Y_DATA,
        H_DATA,
        "(d) Data problem",
        [
            r"opens: unit missing on $\geq 2$ consecutive days",
            r"while $\geq 50\,\%$ of its peers report",
            "closes: first day the unit reports again",
        ],
        ours=True,
        muted=True,
    )

    # Fleet-wide folding of outage and lasting-loss alarms.
    fold_y0, fold_y1 = Y_LAST - H_LAST / 2, Y_OUT + H_OUT / 2
    block(
        ax,
        X_FOLD,
        (fold_y0 + fold_y1) / 2,
        fold_y1 - fold_y0,
        "fleet-wide\nevent",
        [
            r"$\geq 30\,\%$ of the",
            "group alarm",
            "the same day",
            r"$\rightarrow$ one group",
            "event",
            "",
            "otherwise the",
            "unit alarms",
            "pass",
        ],
        ours=True,
        muted=True,
        align="center",
    )
    for y in (Y_OUT, Y_LAST):
        link(ax, (X_TYPE[1], y), (X_FOLD[0], y))

    # Operator actions.
    act: dict[str, Any] = {"ours": False, "align": "center"}
    block(ax, X_ACT, Y_OUT, 9.0, None, ["dispatch", "(days)"], **act)
    block(ax, X_ACT, Y_LAST, 9.0, None, ["plan repair", "(weeks)"], **act)
    block(ax, X_ACT, Y_GROUP, 8.0, None, ["investigate", "site-wide cause"], **act)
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
