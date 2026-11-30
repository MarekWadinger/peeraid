"""Realised false alarms per turbine-year of each method on the three wind farms, against reference rates.

Single column, one row per method: each farm as a small marker, the pooled rate as a large diamond with its value
on the right (the withheld Hill of Towie year is one farm). Rates at published settings are read from

* ``results/split_baselines/wind.csv`` (variant ``D_split``, mode ``published``; methods ``ours_outage_type``,
  ``rule_xy``, ``peers_leloux``),
* ``results/withheld_hot2025/verdict.json`` (our false alarms per turbine-year with the exemption),
* ``results/review/B_on_delay.csv`` (the published per-test peer rule, row "Peer rule, 1 d").

Dotted lines mark the reference rates 0.5 / 3.3 / 8 per turbine-year of
``research/literature/10b_workload_wind_standards.md`` (section 3, D8). A rate of exactly zero (Kelmarsh, peer rule 3 d)
is drawn as a left-pointing marker at the axis edge. The published workload ladder (problem alarms, interventions)
is cited in the caption, not drawn.

Run from the repository root::

    uv run python scripts/fig_workload_ladder.py

Writes ``paper/figures/workload_ladder.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
WIND_CSV = ROOT / "results" / "split_baselines" / "wind.csv"
WITHHELD_JSON = ROOT / "results" / "withheld_hot2025" / "verdict.json"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = figstyle.MM_PER_INCH
WIDTH_MM = figstyle.COLUMN_MM
HEIGHT_MM = 61.9  # 7.1 mm per method row above the 16.44 mm bottom margin and legend

# Neutrals shared with scripts/graphical_abstract.py; method colours and type sizes from scripts/figstyle.py.
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
BAND = "#f1f0ec"
FS_MAIN = figstyle.FS
FS_SMALL = figstyle.FS_SMALL

FARMS = ("hot", "penmanshiel", "kelmarsh")
SCOPES = (*FARMS, "pooled")
FARM_NAME = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh", "pooled": "Pooled"}
FARM_MARKER = {"hot": "o", "penmanshiel": "s", "kelmarsh": "^", "pooled": "D"}
MS = 4.6
MS_POOLED = 5.6


# Copied from research/literature/10b_workload_wind_standards.md lines 195-196 (D8: low / central / high).
REFERENCE_LEVELS: tuple[tuple[float, str], ...] = (
    (0.5, "0.5"),
    (3.3, "3.3"),
    (8.0, "8"),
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
    "PeerAID",
    "PeerAID,\nwithheld\nyear",
    "Duration\nrule",
    "Leloux\n2 d",
    "Leloux\n0 d",
)
COMPETITOR_COLUMN = {"rule_xy": 2, "peers_leloux": 3}
# Each row in its method's colour across the paper; the farm is told by the marker shape.
COLUMN_COLOR = {
    0: figstyle.METHOD_COLOR["peeraid"],
    1: figstyle.METHOD_COLOR["peeraid"],
    2: figstyle.METHOD_COLOR["duration"],
    3: figstyle.METHOD_COLOR["peer_2d"],
    4: figstyle.METHOD_COLOR["peer"],
    6: figstyle.METHOD_COLOR["prediction"],
}
PREDICTION_COLUMN = 6  # the prediction rule at its published setting (review_wind_k, review_summarise k_published)
PREDICTION_CSV = ROOT / "results" / "review" / "K_prediction_published.csv"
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

    od = pd.read_csv(ONDELAY_CSV)
    od = od[(od["pair"] == "B1 ours_1d vs Leloux n=1 (leloux_pub)") & (od["bin"] == "all")].set_index("scope")
    for scope in SCOPES:
        points.append(Point(PER_TEST_COLUMN, scope, float(od.loc[scope, "false_per_unit_year_a"]), ours=False))
    pred = pd.read_csv(PREDICTION_CSV).set_index("scope")
    for scope in SCOPES:
        points.append(Point(PREDICTION_COLUMN, scope, float(pred.loc[scope, "fa_per_unit_year"]), ours=False))
    return points, extras


ROWS: tuple[tuple[int, str], ...] = (
    (0, "PeerAID"),
    (1, "PeerAID, withheld"),
    (4, "Peer rule\n(Leloux 2014), 0 d"),
    (2, "Duration rule\n(Severiano 2026)"),
    (3, "Peer rule\n(Leloux 2014), 2 d"),
    (6, "Prediction rule\n(Papatheou 2015)"),
)
X_MIN, X_MAX = 5e-3, 40.0
FARM_DY = {"hot": -0.22, "penmanshiel": 0.0, "kelmarsh": 0.22}


def draw(ax: Axes, points: list[Point]) -> None:
    """One row per method: farms as small markers, pooled as a large diamond with its value."""
    row_of = {col: i for i, (col, _) in enumerate(ROWS)}
    ax.axvspan(REFERENCE_LEVELS[0][0], REFERENCE_LEVELS[-1][0], color=BAND, zorder=0, linewidth=0)
    for level, label in REFERENCE_LEVELS:
        ax.axvline(level, color=figstyle.REFERENCE_GREY, linewidth=1.2, linestyle=(0, (1, 1.5)), zorder=1)
        ax.text(
            level,
            -0.62,
            label,
            ha="center",
            va="bottom",
            fontsize=FS_SMALL,
            color=INK_SOFT,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            zorder=7,
        )
    ax.text(X_MAX * 0.97, -0.62, "pooled", ha="right", va="bottom", fontsize=FS_SMALL, color=INK_SOFT)
    for p in points:
        y = row_of[p.column]
        face = COLUMN_COLOR[p.column]
        if p.column == 1:  # withheld year: one farm, its value printed like a pooled one
            ax.text(X_MAX * 0.97, y, f"{p.value:.2g}", ha="right", va="center", fontsize=FS_SMALL, color=INK)
        if p.scope == "pooled":
            ax.plot(p.value, y, "D", ms=MS_POOLED, mfc=face, mec=INK, mew=0.9, zorder=6)
            ax.text(X_MAX * 0.97, y, f"{p.value:.2g}", ha="right", va="center", fontsize=FS_SMALL, color=INK)
            continue
        x = max(p.value, X_MIN * 1.15)
        marker = "<" if p.value <= 0 else FARM_MARKER[p.scope]
        ax.plot(
            x,
            y + FARM_DY[p.scope],
            marker,
            ms=MS,
            mfc=face,
            mec=INK,
            mew=0.4,
            zorder=5,
            clip_on=False,
        )
    ax.set_yticks(range(len(ROWS)), [name for _, name in ROWS])
    ax.set_ylim(len(ROWS) - 0.5, -0.7)
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("False alarms per turbine-year", fontsize=FS_MAIN, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_DARK)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, labelsize=FS_MAIN, labelcolor=INK)
    ax.tick_params(axis="x", which="both", colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="x", which="major", color="#e6e5e1", linewidth=0.5, zorder=0)
    handles = [
        Line2D(
            [], [], linestyle="none", marker=FARM_MARKER[s], ms=MS, mfc="white", mec=INK, mew=0.6, label=FARM_NAME[s]
        )
        for s in FARMS
    ] + [Line2D([], [], linestyle="none", marker="D", ms=MS_POOLED, mfc="white", mec=INK, mew=0.9, label="Pooled")]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.23, -0.2),
        ncol=4,
        frameon=False,
        fontsize=FS_SMALL,
        handletextpad=0.2,
        columnspacing=0.9,
        labelcolor=INK,
    )


def main() -> None:
    """Render the workload figure (single column) to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figstyle.apply()
    points, _ = read_points()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    draw(ax, points)
    # Plot area kept at its earlier size in mm (bottom 19.44 mm, height 49.68 mm of the 72 mm figure).
    fig.subplots_adjust(left=0.36, right=0.97, bottom=16.44 / HEIGHT_MM, top=(16.44 + 42.58) / HEIGHT_MM)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "workload_ladder.pdf")
    fig.savefig(OUT_DIR / "workload_ladder.png", dpi=300)
    plt.close(fig)
    for p in points:
        print(f"{ROWS[[c for c, _ in ROWS].index(p.column)][1]:26s} {p.scope:12s} false {p.value:.3f}")


if __name__ == "__main__":
    main()
