"""Workload ladder: published wind O&M event rates next to the realised alarms of each method.

Left panel (a): the published wind workload ladder per turbine-year (raw problem alarms down to component-failure
stops). These values exist only in the AI working note ``research/literature/10b_workload_wind_standards.md``;
they are copied below, each with the note's line number. Right panel (b): realised false alarms per turbine-year at
published settings, read from

* ``results/split_baselines/wind.csv`` (variant ``D_split``, mode ``published``, scopes hot / penmanshiel /
  kelmarsh / pooled; methods ``ours_outage_type``, ``rule_xy``, ``peers_leloux``, ``v2021``; the ``detail`` rows
  carry our total openings per turbine-year, ``open_rate``),
* ``results/withheld_hot2025/verdict.json`` (our false alarms per turbine-year with the exemption, our openings and
  the labelled episodes of the withheld Hill of Towie year),
* ``results/eswa2024_reference/wind_published.csv`` (method ``safeband``, every scope),
* ``results/review/B_on_delay.csv`` (the ``Leloux 1 d`` column).

For our alarm, panel (b) also shows each farm's labelled fault rate (``n_episodes / unit_years``) and our total
openings per turbine-year, so false alarms, all openings and real faults can be compared. Dashed lines mark the
reference rates 0.5 / 3.3 / 8 per turbine-year of the same note (section 3, D8). An exact zero is drawn in a
separate strip below the log axis (a log axis has no zero).

Run from the repository root::

    uv run python scripts/fig_workload_ladder.py

Writes ``paper/figures/workload_ladder.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
WIND_CSV = ROOT / "results" / "split_baselines" / "wind.csv"
WITHHELD_JSON = ROOT / "results" / "withheld_hot2025" / "verdict.json"
ESWA_CSV = ROOT / "results" / "eswa2024_reference" / "wind_published.csv"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 140.0
HEIGHT_MM = 96.0

# Palette and type sizes shared with scripts/graphical_abstract.py.
ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
BAND = "#f1f0ec"
FS_MAIN = 7.5
FS_SMALL = 7.0
FS_TINY = 6.3

Y_MIN, Y_MAX = 5e-3, 4e3

FARMS = ("hot", "penmanshiel", "kelmarsh")
SCOPES = (*FARMS, "pooled")
FARM_NAME = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh", "pooled": "Pooled"}
FARM_MARKER = {"hot": "o", "penmanshiel": "s", "kelmarsh": "^", "pooled": "D"}
FARM_DX = {"hot": -0.3, "penmanshiel": -0.1, "kelmarsh": 0.1, "pooled": 0.3}
MS = 4.6
MS_POOLED = 5.6


@dataclass(frozen=True)
class Rung:
    """One rung of the published workload ladder (per turbine-year)."""

    name: str
    lo: float
    hi: float
    value_text: str
    source: str
    label_log10: float  # where the two-line label sits, placed off the reference lines
    mid: float | None = None


# Copied from research/literature/10b_workload_wind_standards.md (section 2 ladder, lines 119-129; section 1 rows).
RUNGS: tuple[Rung, ...] = (
    # line 121 (ladder), lines 139 (D1) and 140 (by make): 1,345,036 / 1,320 = 1,019 alarms per WT-yr,
    # 191-1,568 by make.
    Rung("Problem alarms", 191.0, 1568.0, "1,019", "Reder 2016, onshore; 191–1,568 by make", 2.95, mid=1019.0),
    # ponytail: the SPARTA forced-outage rung (23-63, line 122) is left out: a report without DOI, not in the bib.
    # line 125: corrective interventions ~8.2 (Walgern 2026, 3 MW); 8.3, ~10 from year 3 (Carroll 2016, line 53).
    Rung("Corrective interventions", 8.2, 10.0, "8.2–10", "Walgern 2026; Carroll 2016, offshore", 1.32),
    # line 126: failures with a spare part, 3.3 onshore, 4.3 offshore (Walgern 2026).
    Rung("Spare-part failures", 3.3, 4.3, "3.3–4.3", "Walgern 2026, onshore 3.3 / offshore 4.3", 0.03),
    # line 128: component-failure stops only, 0.19-0.52 (Reder 2016, Table 3).
    Rung("Component-failure stops", 0.19, 0.52, "0.19–0.52", "Reder 2016, onshore", -0.95),
)

# Copied from research/literature/10b_workload_wind_standards.md lines 195-196 (D8: low / central / high).
REFERENCE_LEVELS: tuple[tuple[float, str], ...] = (
    (0.5, "0.5 component-failure stops"),
    (3.3, "3.3 onshore failures (spare part)"),
    (8.0, "8 offshore corrective visits"),
)


@dataclass(frozen=True)
class Point:
    """One realised rate in panel (b)."""

    column: int
    scope: str
    value: float
    ours: bool


@dataclass(frozen=True)
class OursExtra:
    """Our total openings and the labelled fault rate at one farm, per turbine-year."""

    column: int
    scope: str
    openings: float
    faults: float


COLUMNS: tuple[str, ...] = (
    "Ours",
    "Ours,\nwithheld\nyear",
    "Duration\nrule",
    "Leloux\n3 d",
    "Leloux\n1 d",
    "2021\nmethod",
    "ESWA\n2024",
)
COMPETITOR_COLUMN = {"rule_xy": 2, "peers_leloux": 3, "v2021": 5}
PER_TEST_COLUMN = 4  # published per-test peer rule (leloux_pub), exempt rates from review analysis B
ONDELAY_CSV = ROOT / "results" / "review" / "B_on_delay.csv"
WITHHELD_SCOPE = "hot"


def read_points() -> tuple[list[Point], list[OursExtra]]:
    """Read every realised rate plotted in panel (b)."""
    df = pd.read_csv(WIND_CSV)
    split = df[df["variant"] == "D_split"]
    pub = split[split["mode"] == "published"]
    detail = split[split["mode"] == "detail"].set_index("scope")
    points: list[Point] = []
    extras: list[OursExtra] = []
    for scope in SCOPES:
        rows = pub[pub["scope"] == scope].set_index("method")
        ours = rows.loc["ours_outage_type"]
        points.append(Point(0, scope, float(ours["fa_per_unit_year"]), ours=True))
        for method, col in COMPETITOR_COLUMN.items():
            points.append(Point(col, scope, float(rows.loc[method, "fa_per_unit_year"]), ours=False))
        if scope in FARMS:
            # Total openings per turbine-year: the ``open_rate`` of the farm's ``detail`` row (all openings of our
            # outage alarm, true and false, divided by turbine-years). It is larger than fa / (1 - precision)
            # because ``fa_per_unit_year`` counts false openings after the exemption. The labelled fault rate is
            # the farm's labelled episodes divided by its turbine-years.
            extras.append(
                OursExtra(
                    0,
                    scope,
                    float(detail.loc[scope, "open_rate"]),
                    float(ours["n_episodes"]) / float(ours["unit_years"]),
                )
            )

    verdict = json.loads(WITHHELD_JSON.read_text())
    held = verdict["ours_published"]
    points.append(Point(1, WITHHELD_SCOPE, float(held["false_rate_exempt"]), ours=True))
    extras.append(
        OursExtra(1, WITHHELD_SCOPE, float(held["open_rate"]), float(held["n_episodes"]) / float(held["unit_years"]))
    )

    eswa = pd.read_csv(ESWA_CSV)
    for scope in SCOPES:
        row = eswa[(eswa["scope"] == scope) & (eswa["method"] == "safeband")]
        points.append(Point(6, scope, float(row["fa_per_unit_year"].iloc[0]), ours=False))
    od = pd.read_csv(ONDELAY_CSV)
    od = od[(od["pair"] == "B1 ours_1d vs Leloux n=1 (leloux_pub)") & (od["bin"] == "all")].set_index("scope")
    for scope in SCOPES:
        points.append(Point(PER_TEST_COLUMN, scope, float(od.loc[scope, "false_per_unit_year_a"]), ours=False))
    return points, extras


def column_x(column: int, scope: str) -> float:
    """x position of a marker: farms side by side inside a column; the withheld year is a single farm."""
    return float(column) if column == 1 else column + FARM_DX[scope]


def draw_ladder(ax: Axes) -> None:
    """Panel (a): published rungs as range bars on the right; labels in the gaps between the reference lines."""
    bar_x, half = 4.25, 0.17
    text_x = bar_x - half - 0.22
    for rung in RUNGS:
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
        centre = math.sqrt(rung.lo * rung.hi)
        ly = 10**rung.label_log10
        ax.plot([text_x + 0.05, bar_x - half - 0.03], [ly, centre], color=GREY_DARK, linewidth=0.5, zorder=2)
        ax.text(text_x, ly, f"{rung.name}  {rung.value_text}", ha="right", va="bottom", fontsize=FS_SMALL, color=INK)
        ax.text(text_x, ly, rung.source, ha="right", va="top", fontsize=FS_TINY, color=INK_SOFT)
    for level, label in REFERENCE_LEVELS:
        ax.text(0.08, level * 0.9, label, ha="left", va="top", fontsize=FS_TINY, color=INK_SOFT)
    ax.set_xlim(0.0, 4.6)


def draw_points(ax: Axes, strip: Axes, points: list[Point], extras: list[OursExtra]) -> None:
    """Panel (b): realised false alarms; for ours also all openings and the labelled fault rate."""
    ax.axhspan(REFERENCE_LEVELS[0][0], REFERENCE_LEVELS[-1][0], color=BAND, zorder=0, linewidth=0)
    for e in extras:
        x = column_x(e.column, e.scope)
        ax.plot([x - 0.1, x + 0.1], [e.faults, e.faults], color=INK, linewidth=1.4, zorder=7, solid_capstyle="butt")
        ax.plot(x, e.openings, FARM_MARKER[e.scope], ms=MS, mfc="white", mec=ACCENT, mew=1.0, zorder=4)
        ax.plot([x, x], [e.faults, e.openings], color=ACCENT, linewidth=0.5, zorder=3)
    for p in points:
        x = column_x(p.column, p.scope)
        pooled = p.scope == "pooled"
        face = ACCENT if p.ours else GREY
        edge = ACCENT_EDGE if p.ours else (INK if pooled else GREY_EDGE)
        style: dict[str, Any] = {
            "ms": MS_POOLED if pooled else MS,
            "mfc": face,
            "mec": edge,
            "mew": 1.0 if pooled else 0.6,
            "zorder": 6,
            "clip_on": False,
        }
        target = ax if p.value > 0 else strip
        target.plot(x, p.value if p.value > 0 else 0.0, FARM_MARKER[p.scope], **style)
    strip.set_xticks(range(len(COLUMNS)), COLUMNS)
    for a in (ax, strip):
        a.set_xlim(-0.55, len(COLUMNS) - 0.45)
    strip.set_xlabel(
        "Realised false alarms per turbine-year\n(exempt; published thresholds)", fontsize=FS_MAIN, color=INK
    )

    farm_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=FARM_MARKER[s],
            ms=MS_POOLED if s == "pooled" else MS,
            mfc=GREY,
            mec=INK if s == "pooled" else GREY_EDGE,
            mew=1.0 if s == "pooled" else 0.6,
            label=FARM_NAME[s],
        )
        for s in SCOPES
    ]
    kind_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            ms=MS,
            mfc=ACCENT,
            mec=ACCENT_EDGE,
            mew=0.6,
            label="Ours: false alarms (exempt)",
        ),
        Line2D(
            [], [], linestyle="none", marker="o", ms=MS, mfc="white", mec=ACCENT, mew=1.0, label="Ours: all openings"
        ),
        Line2D([], [], color=INK, linewidth=1.4, label="Labelled fault rate"),
        Patch(facecolor=BAND, edgecolor="none", label="Reference range 0.5–8 (our assumption)"),
    ]
    ax.legend(
        handles=farm_handles + kind_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        fontsize=FS_TINY,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0.2,
        labelcolor=INK,
        handlelength=1.4,
    )


def style_axis(ax: Axes) -> None:
    """Log y axis, recessive spines and grid, dashed reference lines."""
    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, Y_MAX)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY_DARK)
    ax.spines["left"].set_linewidth(0.6)
    ax.tick_params(colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="y", which="major", color="#e6e5e1", linewidth=0.5, zorder=0)
    for level, _ in REFERENCE_LEVELS:
        ax.axhline(level, color=INK_SOFT, linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)


def style_strip(strip: Axes, *, show_zero: bool) -> None:
    """The zero strip under a log axis: one tick at 0, bottom spine, break marks on the left spine."""
    strip.set_ylim(-1.0, 1.0)
    for side in ("top", "right"):
        strip.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        strip.spines[side].set_color(GREY_DARK)
        strip.spines[side].set_linewidth(0.6)
    strip.tick_params(colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    strip.tick_params(axis="x", length=0)
    if show_zero:
        strip.set_yticks([0.0], ["0"])
        # Axis-break marks between the log axis and the zero strip.
        kw: dict[str, Any] = {"transform": strip.transAxes, "color": GREY_DARK, "linewidth": 0.6, "clip_on": False}
        for dy in (1.25, 1.55):
            strip.plot([-0.012, 0.012], [dy - 0.12, dy + 0.12], **kw)
    else:
        strip.spines["left"].set_visible(False)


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
    points, extras = read_points()
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    grid = fig.add_gridspec(2, 2, width_ratios=(5.0, 6.0), height_ratios=(1.0, 0.055), wspace=0.04, hspace=0.06)
    ax_l = fig.add_subplot(grid[0, 0])
    ax_r = fig.add_subplot(grid[0, 1], sharey=ax_l)
    strip_l = fig.add_subplot(grid[1, 0], sharex=ax_l)
    strip_r = fig.add_subplot(grid[1, 1], sharex=ax_r, sharey=strip_l)
    for ax in (ax_l, ax_r):
        style_axis(ax)
    style_strip(strip_l, show_zero=True)
    style_strip(strip_r, show_zero=False)
    draw_ladder(ax_l)
    draw_points(ax_r, strip_r, points, extras)
    strip_l.set_xticks([])
    strip_l.set_xlabel("Published wind workload", fontsize=FS_MAIN, color=INK)
    ax_r.tick_params(axis="y", left=False, labelleft=False)
    ax_r.spines["left"].set_visible(False)
    strip_r.tick_params(axis="y", left=False, labelleft=False)
    ax_l.set_ylabel("Events per turbine-year", fontsize=FS_MAIN, color=INK)
    for ax, letter in ((ax_l, "(a)"), (ax_r, "(b)")):
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_MAIN, color=INK)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.95)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "workload_ladder.pdf")
    fig.savefig(OUT_DIR / "workload_ladder.png", dpi=300)
    plt.close(fig)
    for p in points:
        print(f"{COLUMNS[p.column].replace(chr(10), ' '):24s} {p.scope:12s} false {p.value:.3f}")
    for e in extras:
        print(
            f"{COLUMNS[e.column].replace(chr(10), ' '):24s} {e.scope:12s} open {e.openings:.3f} faults {e.faults:.3f}"
        )


if __name__ == "__main__":
    main()
