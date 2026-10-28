"""Forest plot of the wind recall difference (ours minus competitor) at each competitor's false-alarm count.

Rows are grouped by competitor; inside each group Hill of Towie, Penmanshiel, Kelmarsh, the pooled estimate
(emphasised in bold black) and the withheld Hill of Towie 2025 year. Text columns give the difference with its 95 %
interval, the absolute recalls (ours vs competitor) and the matched false alarms per turbine-year. Data:

* ``results/split_baselines/wind.csv``: variant ``D_split``, mode ``matched``; the rows with ``method == vs`` carry
  ``diff_recall_ours_minus_comp``, ``ci_lo``, ``ci_hi``, the competitor's ``recall`` and the matched
  ``fa_per_unit_year``; the ``ours_outage_type`` row of the same ``vs`` carries our recall. Competitors: the duration
  rule (``rule_xy``), the peer rule after Leloux (``peers_leloux``) and the 2021 method (``v2021``).
* ``results/eswa2024_reference/wind_matched.csv``: ``vs == "safeband"`` (ESWA 2024), same columns.
* ``results/withheld_hot2025/summary.csv``: the withheld Hill of Towie 2025 year (``diff``, ``ci_lo``, ``ci_hi``,
  ``recall_ours_matched``, ``recall_competitor``, ``competitor_false_per_turbine_year_exempt``, ``matchable``).
  ESWA 2024 was not run on the withheld year.

A cell without a row, or with ``matchable == False``, is not matchable (the competitor raises too few alarms to
match). A pooled row that dropped farms says so in its label (read from ``fleets_dropped``).

Run from the repository root::

    uv run python scripts/fig_forest.py

Writes ``paper/figures/forest_wind.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
WIND_CSV = ROOT / "results" / "split_baselines" / "wind.csv"
ESWA_CSV = ROOT / "results" / "eswa2024_reference" / "wind_matched.csv"
WITHHELD_CSV = ROOT / "results" / "withheld_hot2025" / "summary.csv"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 150.0
HEIGHT_MM = 104.0

# Palette and type sizes shared with scripts/graphical_abstract.py.
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
FS_MAIN = 7.5
FS_SMALL = 7.0

WITHHELD = "withheld"
SCOPES = ("hot", "penmanshiel", "kelmarsh", "pooled", WITHHELD)
SCOPE_NAME = {
    "hot": "Hill of Towie",
    "penmanshiel": "Penmanshiel",
    "kelmarsh": "Kelmarsh",
    "pooled": "Pooled",
    WITHHELD: "Hill of Towie 2025 (withheld)",
}
COMPETITORS: tuple[tuple[str, str], ...] = (
    ("rule_xy", "vs Duration rule"),
    ("peers_leloux", "vs Peer rule (Leloux), 3 d"),
    ("v2021", "vs 2021 method"),
    ("safeband", "vs ESWA 2024"),
)
X_MIN, X_MAX = -0.3, 1.05
# Plot area and text columns, in figure fraction.
PLOT_LEFT, PLOT_RIGHT = 0.262, 0.545
COL_DIFF, COL_RECALL, COL_FA = 0.565, 0.74, 0.99


@dataclass(frozen=True)
class Cell:
    """One forest row: a competitor at one scope; ``diff`` is None when not matchable."""

    competitor: str
    scope: str
    label: str
    diff: float | None = None
    lo: float | None = None
    hi: float | None = None
    recall_ours: float | None = None
    recall_comp: float | None = None
    fa: float | None = None
    note: str = "not matchable"


def read_source() -> pd.DataFrame:
    """All matched-mode rows (ours and competitors) of both split sources."""
    wind = pd.read_csv(WIND_CSV)
    wind = wind[(wind["variant"] == "D_split") & (wind["mode"] == "matched")]
    return pd.concat([wind, pd.read_csv(ESWA_CSV)], ignore_index=True)


def _pooled_label(source: pd.DataFrame, competitor: str) -> str:
    """'Pooled', or 'Pooled (excl. ...)' when the ours row of that comparison dropped farms."""
    ours = source[(source["vs"] == competitor) & (source["scope"] == "pooled") & (source["method"] != competitor)]
    dropped = ours["fleets_dropped"].dropna()
    if dropped.empty:
        return SCOPE_NAME["pooled"]
    names = ", ".join(SCOPE_NAME[f] for f in str(dropped.iloc[0]).split(","))
    return f"Pooled (excl. {names})"


def _withheld_cell(withheld: pd.DataFrame, comp: str) -> Cell:
    """The withheld-year row of one competitor."""
    label = SCOPE_NAME[WITHHELD]
    hit = withheld[withheld["competitor"] == comp]
    if hit.empty:
        return Cell(comp, WITHHELD, label, note="not run on this year")
    r = hit.iloc[0]
    if not bool(r["matchable"]):
        return Cell(comp, WITHHELD, label)
    return Cell(
        comp,
        WITHHELD,
        label,
        float(r["diff"]),
        float(r["ci_lo"]),
        float(r["ci_hi"]),
        float(r["recall_ours_matched"]),
        float(r["recall_competitor"]),
        float(r["competitor_false_per_turbine_year_exempt"]),
    )


def read_cells() -> list[Cell]:
    """Read every forest row, in plotting order."""
    source = read_source()
    withheld = pd.read_csv(WITHHELD_CSV)
    cells: list[Cell] = []
    for comp, _ in COMPETITORS:
        for scope in SCOPES:
            if scope == WITHHELD:
                cells.append(_withheld_cell(withheld, comp))
                continue
            label = _pooled_label(source, comp) if scope == "pooled" else SCOPE_NAME[scope]
            sel = source[(source["vs"] == comp) & (source["scope"] == scope)]
            comp_row = sel[sel["method"] == comp]
            ours_row = sel[sel["method"] == "ours_outage_type"]
            if comp_row.empty or ours_row.empty:
                cells.append(Cell(comp, scope, label))
                continue
            r = comp_row.iloc[0]
            cells.append(
                Cell(
                    comp,
                    scope,
                    label,
                    float(r["diff_recall_ours_minus_comp"]),
                    float(r["ci_lo"]),
                    float(r["ci_hi"]),
                    float(ours_row.iloc[0]["recall"]),
                    float(r["recall"]),
                    float(r["fa_per_unit_year"]),
                )
            )
    return cells


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _rate(value: float) -> str:
    """False alarms per turbine-year: two decimals, three below 0.1, a bare 0 for an exact zero."""
    if value == 0:
        return "0"
    return f"{value:.3f}" if value < 0.1 else f"{value:.2f}"


def draw(ax: Axes, cells: list[Cell]) -> None:
    """Draw grouped rows, intervals, the zero line and the text columns."""
    y = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    header_ys: list[tuple[float, str]] = []
    col = blended_transform_factory(ax.figure.transFigure, ax.transData)
    header_trans = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for comp, title in COMPETITORS:
        header_ys.append((y, title))
        y -= 1.0
        group_top = y
        for cell in (c for c in cells if c.competitor == comp):
            if cell.scope == WITHHELD:
                y -= 0.25  # the withheld year is a separate data set
            pooled = cell.scope == "pooled"
            weight = "bold" if pooled else "normal"
            yticks.append(y)
            ylabels.append(cell.label)
            text: dict[str, Any] = {"transform": col, "va": "center", "fontsize": FS_SMALL, "fontweight": weight}
            if cell.diff is None or cell.lo is None or cell.hi is None or cell.fa is None:
                ax.text(COL_DIFF, y, cell.note, ha="left", color=INK_SOFT, **text)
            else:
                color = INK if pooled else GREY_DARK
                ax.plot(
                    [cell.lo, cell.hi],
                    [y, y],
                    color=color,
                    linewidth=1.6 if pooled else 1.0,
                    solid_capstyle="butt",
                    zorder=3,
                )
                marker = "D" if pooled else ("s" if cell.scope == WITHHELD else "o")
                face = "white" if cell.scope == WITHHELD else color
                ax.plot(cell.diff, y, marker, ms=5.0 if pooled else 3.6, mfc=face, mec=color, mew=0.8, zorder=4)
                diff = _minus(f"{cell.diff:+.2f} [{cell.lo:.2f}, {cell.hi:.2f}]")
                ax.text(COL_DIFF, y, diff, ha="left", color=INK, **text)
                ax.text(
                    COL_RECALL, y, f"{cell.recall_ours:.2f} vs {cell.recall_comp:.2f}", ha="left", color=INK, **text
                )
                ax.text(COL_FA, y, _rate(cell.fa), ha="right", color=INK, **text)
            y -= 1.0
        ax.plot([0.0, 0.0], [group_top + 0.5, y + 0.5], color=INK_SOFT, linewidth=0.7, zorder=2)
        y -= 0.35
    for hy, title in header_ys:
        ax.text(0.01, hy, title, transform=header_trans, ha="left", va="center", fontsize=FS_MAIN, fontweight="bold")
    head: dict[str, Any] = {
        "transform": col,
        "va": "bottom",
        "fontsize": FS_SMALL,
        "color": INK_SOFT,
        "linespacing": 1.1,
    }
    ax.text(COL_DIFF, 0.1, "Difference\n[95 % CI]", ha="left", **head)
    ax.text(COL_RECALL, 0.1, "Recall, ours\nvs competitor", ha="left", **head)
    ax.text(COL_FA, 0.1, "Matched false alarms\nper turbine-year", ha="right", **head)
    ax.set_yticks(yticks, ylabels)
    for tick, label in zip(ax.get_yticklabels(), ylabels, strict=True):
        if label.startswith("Pooled"):
            tick.set_fontweight("bold")
    ax.set_ylim(y + 0.6, 0.9)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(
        "Recall difference at the competitor's false-alarm count\n(ours − competitor)",
        fontsize=FS_MAIN,
        color=INK,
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
    fig.subplots_adjust(left=PLOT_LEFT, right=PLOT_RIGHT, bottom=0.115, top=0.94)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "forest_wind.pdf")
    fig.savefig(OUT_DIR / "forest_wind.png", dpi=300)
    plt.close(fig)
    for c in cells:
        print(
            f"{c.competitor:13s} {c.label:32s} {c.diff} [{c.lo}, {c.hi}] {c.recall_ours} vs {c.recall_comp} fa {c.fa}"
        )


if __name__ == "__main__":
    main()
