"""Per-test level to alarms per unit-year for n-on delays (no off-delay), daily tests.

Curves are ``opening_rate(alpha, n, m=0) * DAYS_PER_YEAR`` from ``anomalydetection.scoring`` (openings per test
times 365.25 daily tests per unit-year; the renewal formula is not reimplemented here). Marked: Leloux's published
design point, 0.3 % type-I error per test with a plain per-test alarm (n = 1), the same level with the on-delay
of our port (n = 3, ``anomalydetection.peer.peers_leloux``; drawn on the axis floor when below it), and the
reference rates 0.5 / 3.3 / 8 per unit-year.

Sources of the two non-computed inputs:

* 0.3 % per test: ``research/literature/08c_industry_problems.md`` line 154 (Leloux 2014, sec. 3.2), the same value
  as ``experiments/bench_fixes.py`` line 58 and ``experiments/safeprocess_summary.py`` line 514.
* 0.5 / 3.3 / 8 per unit-year: ``research/literature/10b_workload_wind_standards.md`` lines 195-196 (D8).

Run from the repository root::

    uv run python scripts/fig_rate_conversion.py

Writes ``paper/figures/rate_conversion.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from anomalydetection.scoring import DAYS_PER_YEAR, opening_rate

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = figstyle.MM_PER_INCH
WIDTH_MM = figstyle.COLUMN_MM
HEIGHT_MM = 62.0

# Palette shared with scripts/graphical_abstract.py; type sizes from scripts/figstyle.py.
ACCENT = "#d95926"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
FS_MAIN = figstyle.FS
FS_SMALL = figstyle.FS_SMALL

ALPHA_MIN, ALPHA_MAX = 1e-4, 1e-1
Y_MIN, Y_MAX = 1e-4, 100.0
ON_DELAYS: tuple[int, ...] = (1, 3, 7)
DELAY_COLOR = {1: INK, 3: GREY_DARK, 7: GREY_EDGE}
LABEL_ALPHA = {1: 1.7e-4, 3: 2.5e-2, 7: 8e-2}  # where each curve gets its direct label

# 0.3 % type-I error per test (Leloux 2014); research/literature/08c_industry_problems.md line 154.
LELOUX_ALPHA = 0.003
LELOUX_N = 1
# The Peer rule as we ported it: the same 0.3 % level, alarm after n = 3 consecutive valid days
# (``anomalydetection.peer.peers_leloux`` default ``n=3``).
PORTED_N = 3
# research/literature/10b_workload_wind_standards.md lines 195-196 (D8: low / central / high).
# The side says where the label sits: the 0.5 label goes right, clear of the n = 1 curve.
REFERENCE_LEVELS: tuple[tuple[float, str, str], ...] = (
    (0.5, "0.5 component-failure stops", "right"),
    (3.3, "3.3 onshore failures (spare part)", "left"),
    (8.0, "8 offshore corrective visits", "left"),
)


def per_unit_year(alpha: float, n: int) -> float:
    """Alarm openings per unit-year for daily tests at per-test level ``alpha`` and on-delay ``n`` (m = 0)."""
    return opening_rate(alpha, n, 0) * DAYS_PER_YEAR


def _sci(value: float) -> str:
    """``9.8 × 10⁻⁶`` style mathtext for a small positive number."""
    exp = int(np.floor(np.log10(value)))
    return rf"${value / 10**exp:.1f} \times 10^{{{exp}}}$"


def _power(value: float) -> str:
    """``10⁻⁴`` style mathtext for a power of ten."""
    return rf"$10^{{{round(np.log10(value))}}}$"


def draw_curves(ax: Axes) -> None:
    """Conversion curves with direct labels; a curve wholly below the axis gets a note instead."""
    alphas = np.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), 300)
    for n in ON_DELAYS:
        rates = np.array([per_unit_year(float(a), n) for a in alphas])
        ax.plot(alphas, rates, color=DELAY_COLOR[n], linewidth=1.4, zorder=3)
        x_on = LABEL_ALPHA[n]
        if rates.max() < Y_MIN:
            ax.text(ALPHA_MAX / 1.1, Y_MIN * 1.4, f"n = {n}: below\n{_power(Y_MIN)} (off scale)", ha="right",
                    va="bottom", fontsize=FS_SMALL, color=INK_SOFT, linespacing=1.1)  # fmt: skip
        elif n == 1:
            ax.text(x_on, per_unit_year(x_on, n) * 1.8, f"n = {n}", ha="center", va="bottom", fontsize=FS_SMALL,
                    color=INK, zorder=5)  # fmt: skip
        else:
            ax.text(x_on / 1.25, per_unit_year(x_on, n), f"n = {n}", ha="right", va="center", fontsize=FS_SMALL,
                    color=INK, zorder=5)  # fmt: skip


def draw_points(ax: Axes) -> None:
    """The Peer rule (Leloux) as published (n = 1) and as we ported it (n = 3)."""
    lel = per_unit_year(LELOUX_ALPHA, LELOUX_N)
    ax.plot(LELOUX_ALPHA, lel, "o", ms=5.0, mfc="white", mec=INK, mew=0.9, zorder=6)
    ax.annotate(
        f"Peer rule (Leloux), published\n{LELOUX_ALPHA * 100:g} % per test, n = {LELOUX_N}\n= {lel:.2f} per unit-year",
        xy=(LELOUX_ALPHA, lel), xytext=(1.25e-4, 1.1e-2), fontsize=FS_SMALL, color=INK, ha="left", va="center",
        linespacing=1.05, zorder=6,
        arrowprops={"arrowstyle": "-", "color": GREY_DARK, "linewidth": 0.6, "shrinkA": 0, "shrinkB": 3},
    )  # fmt: skip
    ported = per_unit_year(LELOUX_ALPHA, PORTED_N)
    text = (
        f"Peer rule (Leloux), as ported\n{LELOUX_ALPHA * 100:g} % per test, n = {PORTED_N}\n"
        f"= {_sci(ported)} per unit-year"
    )
    if ported >= Y_MIN:
        ax.plot(LELOUX_ALPHA, ported, "s", ms=4.6, mfc="white", mec=GREY_DARK, mew=0.9, zorder=6)
    else:
        # Off scale: a downward marker on the axis floor, at the same alpha as the published point.
        ax.plot(LELOUX_ALPHA, Y_MIN, "v", ms=5.0, mfc="white", mec=GREY_DARK, mew=0.9, zorder=6, clip_on=False)
        text += "\n(below the axis)"
    ax.annotate(
        text, xy=(LELOUX_ALPHA, max(ported, Y_MIN)), xytext=(1.25e-4, 1.15e-4), fontsize=FS_SMALL, color=INK,
        ha="left", va="bottom", linespacing=1.05, arrowprops={"arrowstyle": "-", "color": GREY_DARK, "linewidth": 0.6,
        "shrinkA": 0, "shrinkB": 4}, zorder=6,
    )  # fmt: skip


def draw(ax: Axes) -> None:
    """Conversion curves, labelled reference rates and the two Peer rule (Leloux) points."""
    for level, label, side in REFERENCE_LEVELS:
        ax.axhline(level, color=INK_SOFT, linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)
        x = 1.12e-4 if side == "left" else ALPHA_MAX / 1.12
        ax.text(x, level * 1.08, label, ha=side, va="bottom", fontsize=FS_SMALL, color=INK_SOFT, zorder=2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})  # fmt: skip
    draw_curves(ax)
    draw_points(ax)
    ax.text(0.99, 0.985, "n = consecutive days required (on-delay)", transform=ax.transAxes, ha="right", va="top",
            fontsize=FS_SMALL, color=INK_SOFT)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ALPHA_MIN, ALPHA_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel(r"Per-test level $\alpha$ (daily tests)", fontsize=FS_MAIN, color=INK)
    ax.set_ylabel("False alarms per unit-year", fontsize=FS_MAIN, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY_DARK)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="major", color="#e6e5e1", linewidth=0.5, zorder=0)


def main() -> None:
    """Render the rate-conversion figure to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figstyle.apply()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    draw(ax)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.97)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "rate_conversion.pdf")
    fig.savefig(OUT_DIR / "rate_conversion.png", dpi=300)
    plt.close(fig)
    for n in (LELOUX_N, PORTED_N):
        print(f"Peer rule (Leloux): alpha {LELOUX_ALPHA}, n {n} -> {per_unit_year(LELOUX_ALPHA, n):.4g} per unit-year")
    for n in ON_DELAYS:
        print(f"n={n}: alpha 1e-2 -> {per_unit_year(1e-2, n):.4g}, alpha 1e-1 -> {per_unit_year(1e-1, n):.4g}")


if __name__ == "__main__":
    main()
