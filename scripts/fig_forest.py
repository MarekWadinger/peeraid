"""Forest plot of the wind recall difference (ours minus competitor) at each competitor's false-alarm count.

Rows are grouped by competitor; inside each group Hill of Towie, Penmanshiel, Kelmarsh and the pooled estimate
(emphasised). Data:

* ``results/split_baselines/wind.csv``: variant ``D_split``, mode ``matched``; the rows with
  ``method == vs`` carry ``diff_recall_ours_minus_comp``, ``ci_lo``, ``ci_hi`` (95 % interval) for the
  Severiano-style duration rule (``rule_xy``), the Leloux-type peer rule (``peers_leloux``) and the 2021 method
  (``v2021``).
* ``results/eswa2024_reference/wind_matched.csv``: ``vs == method == "safeband"`` (ESWA 2024).

A farm/competitor cell without a row is not matchable (the competitor raises too few alarms to match) and is
marked "n/c". A pooled row that dropped farms says so in its label (read from ``fleets_dropped``).

Run from the repository root::

    uv run python scripts/fig_forest.py

Writes ``paper/figures/forest_wind.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
WIND_CSV = ROOT / "results" / "split_baselines" / "wind.csv"
ESWA_CSV = ROOT / "results" / "eswa2024_reference" / "wind_matched.csv"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 90.0
HEIGHT_MM = 92.0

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

SCOPES = ("hot", "penmanshiel", "kelmarsh", "pooled")
SCOPE_NAME = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh", "pooled": "Pooled"}
SHORT = {"hot": "HoT", "penmanshiel": "Pen.", "kelmarsh": "Kel."}
COMPETITORS: tuple[tuple[str, str], ...] = (
    ("rule_xy", "vs Severiano-style duration rule"),
    ("peers_leloux", "vs Leloux-type peer rule"),
    ("v2021", "vs 2021 method"),
    ("safeband", "vs ESWA 2024 method"),
)
X_MIN, X_MAX = -0.2, 1.05


@dataclass(frozen=True)
class Cell:
    """One forest row: a competitor at one scope; ``diff`` is None when not matchable."""

    competitor: str
    scope: str
    label: str
    diff: float | None
    lo: float | None
    hi: float | None


def read_source() -> pd.DataFrame:
    """All matched-mode rows (ours and competitors) of both sources."""
    wind = pd.read_csv(WIND_CSV)
    wind = wind[(wind["variant"] == "D_split") & (wind["mode"] == "matched")]
    return pd.concat([wind, pd.read_csv(ESWA_CSV)], ignore_index=True)


def _pooled_label(source: pd.DataFrame, competitor: str) -> str:
    """'Pooled', or 'Pooled (excl. ...)' when the ours row of that comparison dropped farms."""
    ours = source[(source["vs"] == competitor) & (source["scope"] == "pooled") & (source["method"] != competitor)]
    dropped = ours["fleets_dropped"].dropna()
    if dropped.empty:
        return SCOPE_NAME["pooled"]
    names = ", ".join(SHORT[f] for f in str(dropped.iloc[0]).split(","))
    return f"Pooled (excl. {names})"


def read_cells() -> list[Cell]:
    """Read every forest row, in plotting order."""
    source = read_source()
    rows = source[source["method"] == source["vs"]]
    cells: list[Cell] = []
    for comp, _ in COMPETITORS:
        for scope in SCOPES:
            label = _pooled_label(source, comp) if scope == "pooled" else SCOPE_NAME[scope]
            hit = rows[(rows["vs"] == comp) & (rows["scope"] == scope)]
            if hit.empty:
                cells.append(Cell(comp, scope, label, None, None, None))
                continue
            r = hit.iloc[0]
            cells.append(
                Cell(
                    comp,
                    scope,
                    label,
                    float(r["diff_recall_ours_minus_comp"]),
                    float(r["ci_lo"]),
                    float(r["ci_hi"]),
                )
            )
    return cells


def draw(ax: Axes, cells: list[Cell]) -> None:
    """Draw grouped rows, intervals, the zero line and the value column."""
    y = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    header_ys: list[tuple[float, str]] = []
    label_trans = blended_transform_factory(ax.transAxes, ax.transData)
    header_trans = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for comp, title in COMPETITORS:
        header_ys.append((y, title))
        y -= 1.0
        group_top = y
        for cell in (c for c in cells if c.competitor == comp):
            pooled = cell.scope == "pooled"
            yticks.append(y)
            ylabels.append(cell.label)
            if cell.diff is None or cell.lo is None or cell.hi is None:
                ax.text(
                    0.0,
                    y,
                    "n/c",
                    ha="center",
                    va="center",
                    fontsize=FS_SMALL,
                    color=INK_SOFT,
                    zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                )
                ax.text(
                    1.02,
                    y,
                    "not matchable",
                    transform=label_trans,
                    ha="left",
                    va="center",
                    fontsize=FS_SMALL,
                    color=INK_SOFT,
                )
            else:
                color = ACCENT if pooled else GREY_DARK
                edge = ACCENT_EDGE if pooled else GREY_DARK
                ax.plot(
                    [cell.lo, cell.hi],
                    [y, y],
                    color=color,
                    linewidth=1.6 if pooled else 1.0,
                    solid_capstyle="butt",
                    zorder=3,
                )
                ax.plot(
                    cell.diff,
                    y,
                    "D" if pooled else "o",
                    ms=5.0 if pooled else 3.6,
                    mfc=color,
                    mec=edge,
                    mew=0.6,
                    zorder=4,
                )
                ax.text(
                    1.02,
                    y,
                    f"{cell.diff:+.2f} [{cell.lo:.2f}, {cell.hi:.2f}]".replace("-", "\u2212"),
                    transform=label_trans,
                    ha="left",
                    va="center",
                    fontsize=FS_SMALL,
                    color=INK,
                    fontweight="bold" if pooled else "normal",
                )
            y -= 1.0
        ax.plot([0.0, 0.0], [group_top + 0.5, y + 0.5], color=INK_SOFT, linewidth=0.7, zorder=2)
        y -= 0.35
    for hy, title in header_ys:
        ax.text(
            0.015,
            hy,
            title,
            transform=header_trans,
            ha="left",
            va="center",
            fontsize=FS_MAIN,
            color=INK,
            fontweight="bold",
        )
    ax.set_yticks(yticks, ylabels)
    for tick, label in zip(ax.get_yticklabels(), ylabels, strict=True):
        if label.startswith("Pooled"):
            tick.set_fontweight("bold")
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("Recall difference, ours − competitor (95 % CI)", fontsize=FS_MAIN, color=INK)
    ax.text(
        1.02, 0.0, "diff. [95 % CI]", transform=label_trans, ha="left", va="center", fontsize=FS_SMALL, color=INK_SOFT
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_DARK)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, labelsize=FS_SMALL, labelcolor=INK)
    ax.tick_params(axis="x", colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    """Render the wind forest plot to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    cells = read_cells()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    draw(ax, cells)
    fig.subplots_adjust(left=0.27, right=0.72, bottom=0.09, top=0.98)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "forest_wind.pdf")
    fig.savefig(OUT_DIR / "forest_wind.png", dpi=300)
    plt.close(fig)
    for c in cells:
        print(f"{c.competitor:13s} {c.scope:12s} {c.label:24s} {c.diff} [{c.lo}, {c.hi}]")


if __name__ == "__main__":
    main()
