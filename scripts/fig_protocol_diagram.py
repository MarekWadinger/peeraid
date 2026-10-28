"""Evaluation-protocol diagram (double-column figure).

Top: one time axis per wind farm, the first year as history (warm-up only) and the rest as the forward, causal
test; Hill of Towie 2025 as a separate withheld block (sealed, one run, pre-registered). Bottom: the matched
comparison loop (competitor at its published setting -> its false-alarm count -> bisect our outage cut to the
same count -> recall on the same faults -> paired bootstrap, Holm), with side boxes for the PV injection runs
and the CARE benchmark. Dates, sizes and protocol from ``research/results/FINAL_EXPERIMENT.md`` (sections c, d, f).

Drawn entirely with matplotlib patches; palette, font sizes and the turbine icon from
``scripts/graphical_abstract.py``.

Run from the repository root::

    uv run python scripts/fig_protocol_diagram.py

Writes ``paper/figures/protocol_diagram.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from graphical_abstract import (
    ACCENT_EDGE,
    EDGE_LW,
    FS_MAIN,
    FS_SMALL,
    GREY,
    GREY_DARK,
    GREY_EDGE,
    INK,
    INK_SOFT,
    MM_PER_INCH,
    arrow,
    turbine,
)
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 190.0
HEIGHT_MM = 86.0
Y_MIN = 6.0  # the drawing spans y in [Y_MIN, Y_MIN + HEIGHT_MM] (mm)

ACCENT_TINT = "#fbe8df"  # light tint of ACCENT for our method's blocks
GREY_TINT = "#ecebe7"  # light grey for everything else
HIST_FILL = "#e3e2dd"  # history year (warm-up only)
TEST_FILL = GREY_DARK  # forward, causal test
LINE_MM = 3.15
LW = 0.7

# Time axis: x (mm) of 1 Jan 2016 and mm per year.
T0_YEAR, T0_X, MM_PER_YEAR = 2016, 31.0, 11.0
BAR_H = 4.6


@dataclass(frozen=True)
class Farm:
    """One wind farm's history and forward-test span (inclusive dates)."""

    name: str
    units: str
    history: tuple[date, date]
    test: tuple[date, date]


FARMS = [
    Farm(
        "Hill of Towie", "21 turbines", (date(2016, 1, 1), date(2016, 12, 31)), (date(2017, 1, 1), date(2024, 12, 31))
    ),
    Farm("Penmanshiel", "14 turbines", (date(2016, 6, 2), date(2017, 6, 1)), (date(2017, 6, 2), date(2023, 12, 31))),
    Farm("Kelmarsh", "6 turbines", (date(2016, 5, 1), date(2017, 4, 30)), (date(2017, 5, 1), date(2024, 12, 31))),
]
WITHHELD = (date(2025, 1, 1), date(2025, 12, 31))


def tx(d: date, end: bool = False) -> float:
    """x (mm) of a date on the time axis; ``end`` maps an inclusive end date to the end of that day."""
    frac = (d.timetuple().tm_yday - (0 if end else 1)) / (366 if d.year % 4 == 0 else 365)
    return T0_X + (d.year + frac - T0_YEAR) * MM_PER_YEAR


def block(
    ax: Axes,
    x: tuple[float, float],
    yc: float,
    h: float,
    lines: list[str],
    ours: bool = False,
    bold_first: bool = False,
) -> None:
    """Rounded block centred on yc with centred 7 pt lines (first line optionally bold)."""
    face, edge = (ACCENT_TINT, ACCENT_EDGE) if ours else (GREY_TINT, GREY_EDGE)
    ax.add_patch(
        FancyBboxPatch(
            (x[0], yc - h / 2),
            x[1] - x[0],
            h,
            boxstyle="round,pad=0,rounding_size=1.0",
            facecolor=face,
            edgecolor=edge,
            linewidth=0.8 if ours else EDGE_LW + 0.2,
            zorder=1.0,
        )
    )
    top = yc + (len(lines) - 1) * LINE_MM / 2
    for k, s in enumerate(lines):
        bold = bold_first and k == 0
        ax.text(
            (x[0] + x[1]) / 2,
            top - k * LINE_MM,
            s,
            ha="center",
            va="center",
            fontsize=FS_MAIN if bold else FS_SMALL,
            fontweight="bold" if bold else "normal",
            color=INK,
            zorder=3.0,
        )


def label(ax: Axes, x: float, y: float, text: str, ha: str = "left") -> None:
    """Small grey section label (not a title)."""
    ax.text(x, y, text, ha=ha, va="center", fontsize=FS_SMALL, color=INK_SOFT)


def swatch(ax: Axes, x: float, y: float, face: str, edge: str, text: str, hatch: str | None = None) -> None:
    """Legend swatch at (x, y centre) with its text to the right."""
    ax.add_patch(
        Rectangle((x, y - 1.3), 5.0, 2.6, facecolor=face, edgecolor=edge, linewidth=EDGE_LW, hatch=hatch, zorder=2)
    )
    ax.text(x + 6.2, y, text, ha="left", va="center", fontsize=FS_SMALL, color=INK)


def timeline(ax: Axes) -> None:
    """One time axis per wind farm, plus the withheld Hill of Towie 2025 block."""
    y_leg = 88.5
    swatch(ax, T0_X, y_leg, HIST_FILL, GREY_EDGE, "history (first year): warm-up only")
    swatch(ax, T0_X + 48.0, y_leg, TEST_FILL, GREY_DARK, "forward, causal test")
    swatch(ax, T0_X + 82.0, y_leg, "white", INK, "withheld", hatch="//////")

    rows = [79.0, 69.0, 59.0]
    for farm, yc in zip(FARMS, rows, strict=True):
        turbine(ax, 4.6, yc - 3.0, 4.0, GREY)
        ax.text(8.6, yc + 1.2, farm.name, ha="left", va="center", fontsize=FS_MAIN, fontweight="bold", color=INK)
        ax.text(8.6, yc - 2.0, farm.units, ha="left", va="center", fontsize=FS_SMALL, color=INK_SOFT)
        h0, h1 = tx(farm.history[0]), tx(farm.history[1], end=True)
        t0, t1 = tx(farm.test[0]), tx(farm.test[1], end=True)
        ax.add_patch(
            Rectangle((h0, yc - BAR_H / 2), h1 - h0, BAR_H, facecolor=HIST_FILL, edgecolor=GREY_EDGE, lw=EDGE_LW)
        )
        ax.add_patch(
            Rectangle((t0, yc - BAR_H / 2), t1 - t0, BAR_H, facecolor=TEST_FILL, edgecolor=GREY_DARK, lw=EDGE_LW)
        )
        span = f"{farm.test[0]:%b %Y} to {farm.test[1]:%b %Y}"
        ax.text((t0 + t1) / 2, yc, span, ha="center", va="center", fontsize=FS_SMALL, color="white")

    # Withheld year on the Hill of Towie row, linked to its own block.
    y_hot = rows[0]
    w0, w1 = tx(WITHHELD[0]), tx(WITHHELD[1], end=True)
    ax.add_patch(
        Rectangle(
            (w0 + 0.6, y_hot - BAR_H / 2),
            w1 - w0 - 0.6,
            BAR_H,
            facecolor="white",
            edgecolor=INK,
            lw=0.8,
            hatch="//////",
        )
    )
    bx = (147.0, 189.0)
    ax.add_patch(
        FancyBboxPatch(
            (bx[0], y_hot - 7.35),
            bx[1] - bx[0],
            12.0,
            boxstyle="round,pad=0,rounding_size=1.0",
            facecolor="white",
            edgecolor=INK,
            linewidth=0.9,
        )
    )
    lines = ["withheld: Hill of Towie 2025", "sealed, one run, pre-registered", "(history: 2024)"]
    for k, s in enumerate(lines):
        ax.text(
            (bx[0] + bx[1]) / 2,
            y_hot + 1.8 - k * LINE_MM,
            s,
            ha="center",
            va="center",
            fontsize=FS_MAIN if k == 0 else FS_SMALL,
            fontweight="bold" if k == 0 else "normal",
            color=INK if k < 2 else INK_SOFT,
        )
    ax.plot([w1, bx[0]], [y_hot, y_hot], color=INK, lw=LW, ls=(0, (1.5, 1.2)))

    # Year axis.
    y_ax = 52.5
    ax.plot([T0_X, tx(date(2026, 1, 1))], [y_ax, y_ax], color=GREY_DARK, lw=LW)
    for year in range(2016, 2027):
        xx = tx(date(year, 1, 1))
        ax.plot([xx, xx], [y_ax, y_ax + 1.0], color=GREY_DARK, lw=LW)
        if year < 2026:
            label(ax, xx + MM_PER_YEAR / 2, y_ax - 2.0, str(year), ha="center")


def comparison(ax: Axes) -> None:
    """Matched comparison chain with its bisection loop, plus the PV and CARE side boxes."""
    yc, h = 31.0, 15.0
    label(ax, 2.0, 43.5, "matched comparison, per fleet and competitor (wind)")
    xs = [(2.0, 28.0), (32.0, 60.0), (64.0, 90.0), (94.0, 118.0), (122.0, 146.0)]
    texts = [
        ["competitor at", "published setting"],
        ["its false-alarm count", "on this fleet", "(exempt stops excluded;", "uses labels)"],
        ["bisect our outage", r"cut $D_{\mathrm{big}}$ to the", "same count"],
        ["compare recall", "on the same faults"],
        ["paired bootstrap", r"over turbines $\times$", "months, Holm"],
    ]
    for k, (x, t) in enumerate(zip(xs, texts, strict=True)):
        block(ax, x, yc, h, t, ours=k == 2)
    for (_, a1), (b0, _) in zip(xs[:-1], xs[1:], strict=True):
        arrow(ax, (a1, yc), (b0, yc), lw=LW, head=3.0)

    # Bisection loop under the "bisect" block.
    x0, x1 = xs[2]
    ax.add_patch(
        FancyArrowPatch(
            (x1 - 5.0, yc - h / 2),
            (x0 + 5.0, yc - h / 2),
            connectionstyle="arc3,rad=-0.55",
            arrowstyle="-|>,head_length=1.5,head_width=0.9",
            mutation_scale=3.0,
            linewidth=LW,
            color=ACCENT_EDGE,
        )
    )
    loop = [
        "log bisection, 24 steps, until",
        "our count is 0.8 to 1.25 times the target;",
        "no match: marked not comparable",
    ]
    for k, s in enumerate(loop):
        ax.text((x0 + x1) / 2, 17.0 - k * LINE_MM, s, ha="center", va="center", fontsize=FS_SMALL, color=INK_SOFT)

    sx = (153.0, 189.0)
    label(ax, sx[0], 43.5, "other evidence")
    block(ax, sx, 31.0, 15.0, ["PV", "injected steps, ramps,", "1–2 d outages, 20 seeds"], bold_first=True)
    block(ax, sx, 13.5, 11.0, ["CARE", "native protocol"], bold_first=True)


def main() -> None:
    """Render the protocol diagram to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "hatch.linewidth": 0.4,
            "hatch.color": GREY_DARK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, WIDTH_MM)
    ax.set_ylim(Y_MIN, Y_MIN + HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    timeline(ax)
    comparison(ax)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "protocol_diagram.pdf")
    fig.savefig(OUT_DIR / "protocol_diagram.png", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'protocol_diagram.pdf'} and .png")


if __name__ == "__main__":
    main()
