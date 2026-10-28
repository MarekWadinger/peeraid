"""Workload ladder: published wind O&M event rates next to the realised false alarms of each method.

Left panel (a): the revealed wind workload ladder per turbine-year (raw problem alarms down to component-failure
stops). These values exist only in the AI working note ``research/literature/10b_workload_wind_standards.md``;
they are copied below, each with the note's line number. Right panel (b): realised false alarms per
turbine-year at published settings, read from

* ``results/split_baselines/wind.csv`` (variant ``D_split``, mode ``published``, scopes hot / penmanshiel /
  kelmarsh; methods ``ours_outage_type``, ``rule_xy``, ``peers_leloux``, ``v2021``),
* ``results/withheld_hot2025/verdict.json`` (our false alarms per turbine-year with the exemption, withheld
  Hill of Towie year),
* ``results/eswa2024_reference/wind_published.csv`` (method ``safeband``, scope ``pooled``).

Dashed lines mark the 0.5 / 3.3 / 8 per turbine-year levels of the same note (section 3, D8).

Run from the repository root::

    uv run python scripts/fig_workload_ladder.py

Writes ``paper/figures/workload_ladder.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
WIND_CSV = ROOT / "results" / "split_baselines" / "wind.csv"
WITHHELD_JSON = ROOT / "results" / "withheld_hot2025" / "verdict.json"
ESWA_CSV = ROOT / "results" / "eswa2024_reference" / "wind_published.csv"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 140.0
HEIGHT_MM = 80.0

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

Y_MIN, Y_MAX = 2e-3, 4e3
ZERO_Y = 2.9e-3  # where an exact zero is drawn (a log axis has no zero)

FARMS = ("hot", "penmanshiel", "kelmarsh")
FARM_NAME = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh", "pooled": "Pooled"}
FARM_MARKER = {"hot": "o", "penmanshiel": "s", "kelmarsh": "^", "pooled": "D"}
FARM_DX = {"hot": -0.22, "penmanshiel": 0.0, "kelmarsh": 0.22, "pooled": 0.0}


@dataclass(frozen=True)
class Rung:
    """One rung of the published workload ladder (per turbine-year)."""

    name: str
    lo: float
    hi: float
    value_text: str
    source: str
    mid: float | None = None


# Copied from research/literature/10b_workload_wind_standards.md (section 2 ladder, lines 119-129; section 1 rows).
RUNGS: tuple[Rung, ...] = (
    # line 121 (ladder) and line 140 (D1): 1,345,036 / 1,320 = 1,019 alarms per WT-yr, 191-1,568 by make.
    Rung("Problem alarms", 191.0, 1568.0, "1,019", "Reder 2016, onshore; 191–1,568 by make", mid=1019.0),
    # line 122 (ladder 23-63) with the exact yearly values of line 60: 23.35 (earlier mean) to 63.45 (2024-25).
    Rung("Forced outages", 23.35, 63.45, "23–63", "SPARTA 2021–25, offshore"),
    # line 125: corrective interventions ~8.2 (Walgern 2026, 3 MW); 8.3, ~10 from year 3 (Carroll 2016, line 53).
    Rung("Corrective interventions", 8.2, 10.0, "8.2–10", "Walgern 2026; Carroll 2016, offshore"),
    # line 126: failures with a spare part, 3.3 onshore, 4.3 offshore (Walgern 2026).
    Rung("Spare-part failures", 3.3, 4.3, "3.3–4.3", "Walgern 2026, onshore 3.3 / offshore 4.3"),
    # line 128: component-failure stops only, 0.19-0.52 (Reder 2016, Table 3).
    Rung("Component-failure stops", 0.19, 0.52, "0.19–0.52", "Reder 2016, onshore"),
)
LABEL_GAP_DECADES = 0.62  # minimum vertical distance between two-line rung labels

# Copied from research/literature/10b_workload_wind_standards.md lines 195-196 (D8: low / central / high).
REFERENCE_LEVELS: tuple[float, ...] = (0.5, 3.3, 8.0)


@dataclass(frozen=True)
class Point:
    """One realised false-alarm rate in panel (b)."""

    column: int
    scope: str
    value: float
    ours: bool


COLUMNS: tuple[str, ...] = (
    "Ours",
    "Ours,\nwithheld\nyear",
    "Duration\nrule",
    "Leloux-\ntype",
    "2021\nmethod",
    "ESWA\n2024",
)
COMPETITOR_COLUMN = {"rule_xy": 2, "peers_leloux": 3, "v2021": 4}


def read_points() -> list[Point]:
    """Read every realised false-alarm rate plotted in panel (b)."""
    df = pd.read_csv(WIND_CSV)
    pub = df[(df["variant"] == "D_split") & (df["mode"] == "published")]
    points: list[Point] = []
    for farm in FARMS:
        rows = pub[pub["scope"] == farm].set_index("method")
        points.append(Point(0, farm, float(rows.loc["ours_outage_type", "fa_per_unit_year"]), ours=True))
        for method, col in COMPETITOR_COLUMN.items():
            points.append(Point(col, farm, float(rows.loc[method, "fa_per_unit_year"]), ours=False))

    verdict = json.loads(WITHHELD_JSON.read_text())
    points.append(Point(1, "hot", float(verdict["ours_published"]["false_rate_exempt"]), ours=True))

    eswa = pd.read_csv(ESWA_CSV)
    row = eswa[(eswa["scope"] == "pooled") & (eswa["method"] == "safeband")]
    points.append(Point(5, "pooled", float(row["fa_per_unit_year"].iloc[0]), ours=False))
    return points


def spread(targets: list[float], gap: float) -> list[float]:
    """Push label positions (log10, descending) down so neighbours are at least ``gap`` apart."""
    out: list[float] = []
    for t in targets:
        out.append(min(t, out[-1] - gap) if out else t)
    return out


def draw_ladder(ax: Axes) -> None:
    """Panel (a): the published rungs as range bars in one column, labelled with value and source."""
    bar_x, half = 0.0, 0.17
    centres = [math.log10(math.sqrt(r.lo * r.hi)) for r in RUNGS]
    label_ys = spread(centres, LABEL_GAP_DECADES)
    text_x = 0.42
    for rung, c, ly in zip(RUNGS, centres, label_ys, strict=True):
        ax.bar(
            bar_x,
            rung.hi - rung.lo,
            bottom=rung.lo,
            width=2 * half,
            color=GREY,
            edgecolor=GREY_EDGE,
            linewidth=0.5,
            zorder=3,
        )
        if rung.mid is not None:
            ax.plot([bar_x - half, bar_x + half], [rung.mid, rung.mid], color=INK, linewidth=0.8, zorder=4)
        ax.plot(
            [bar_x + half + 0.04, text_x - 0.06],
            [10**c, 10**ly],
            color=GREY_DARK,
            linewidth=0.5,
            zorder=2,
        )
        box = {"facecolor": "white", "edgecolor": "none", "pad": 0.6}
        ax.text(
            text_x,
            10**ly,
            f"{rung.name}  {rung.value_text}",
            ha="left",
            va="bottom",
            fontsize=FS_SMALL,
            color=INK,
            bbox=box,
            zorder=5,
        )
        ax.text(text_x, 10**ly, rung.source, ha="left", va="top", fontsize=FS_SMALL, color=INK_SOFT, bbox=box, zorder=5)
    ax.set_xticks([])
    ax.set_xlim(-0.45, 4.6)
    ax.set_xlabel("Published wind workload", fontsize=FS_MAIN, color=INK)


def draw_points(ax: Axes, points: list[Point]) -> None:
    """Panel (b): realised false alarms per turbine-year, one marker per farm."""
    for p in points:
        x = p.column + (FARM_DX[p.scope] if p.column not in (1, 5) else 0.0)
        face = ACCENT if p.ours else GREY
        edge = ACCENT_EDGE if p.ours else GREY_EDGE
        if p.value > 0:
            ax.plot(x, p.value, FARM_MARKER[p.scope], ms=5.5, mfc=face, mec=edge, mew=0.6, zorder=4, clip_on=False)
        else:
            # Exact zero: drawn at the axis floor as an open marker and labelled.
            ax.plot(x, ZERO_Y, FARM_MARKER[p.scope], ms=5.5, mfc="white", mec=edge, mew=0.8, zorder=4, clip_on=False)
            ax.text(x + 0.14, ZERO_Y, "0", ha="left", va="center", fontsize=FS_SMALL, color=INK_SOFT)
    ax.set_xticks(range(len(COLUMNS)), COLUMNS)
    ax.set_xlim(-0.6, len(COLUMNS) - 0.4)
    ax.set_xlabel("Realised false alarms (published settings)", fontsize=FS_MAIN, color=INK)
    for scope in ("hot", "penmanshiel", "kelmarsh", "pooled"):
        ax.plot([], [], FARM_MARKER[scope], ms=5, mfc="white", mec=INK_SOFT, mew=0.7, label=FARM_NAME[scope])
    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize=FS_SMALL,
        handletextpad=0.3,
        borderaxespad=0.2,
        labelcolor=INK,
    )


def style_axis(ax: Axes) -> None:
    """Log y axis, recessive spines and grid."""
    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, Y_MAX)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY_DARK)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="y", which="major", color="#e6e5e1", linewidth=0.5, zorder=0)
    for level in REFERENCE_LEVELS:
        ax.axhline(level, color=INK_SOFT, linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)


def main() -> None:
    """Render the workload-ladder figure to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    points = read_points()
    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        sharey=True,
        figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH),
        gridspec_kw={"width_ratios": (5.3, 5.7), "wspace": 0.06},
    )
    for ax in (ax_l, ax_r):
        style_axis(ax)
    draw_ladder(ax_l)
    draw_points(ax_r, points)
    ax_r.tick_params(axis="y", left=False)
    ax_r.spines["left"].set_visible(False)
    ax_l.set_ylabel("Events per turbine-year", fontsize=FS_MAIN, color=INK)

    trans = blended_transform_factory(ax_r.transAxes, ax_r.transData)
    for level in REFERENCE_LEVELS:
        ax_r.text(1.01, level, f"{level:g}", transform=trans, ha="left", va="center", fontsize=FS_SMALL, color=INK_SOFT)
    for ax, letter in ((ax_l, "(a)"), (ax_r, "(b)")):
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_MAIN, color=INK)

    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.2, top=0.95)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "workload_ladder.pdf")
    fig.savefig(OUT_DIR / "workload_ladder.png", dpi=300)
    plt.close(fig)
    for p in points:
        print(f"{COLUMNS[p.column].replace(chr(10), ' '):24s} {p.scope:12s} {p.value:.3f}")


if __name__ == "__main__":
    main()
