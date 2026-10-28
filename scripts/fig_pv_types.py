"""PV recall chart: ours vs each competitor at the competitor's alarm count, per fault kind, plus slow ramps.

Data: recall from ``results/review/F_pv_credit.csv`` under the wind credit rule (a new opening inside the fault window
is required; the paper's PV table uses the same rows); the matched false-alarm rate from
``results/split_baselines/pv.csv`` (variant ``D_split``, mode ``matched``, the competitor's row), which is the same
count on the same fault-free fleets.

* Panel (a): for each fault kind (outage: our outage alarm; lasting step and slow ramp: our lasting-loss alarm) and
  competitor, our recall at the competitor's false-alarm rate and the competitor's. Each marker sits on its own
  +-1 SD whisker over the fleet-seed runs (clipped to [0, 1]); ours just below the row line, the competitor just
  above. A comparison run on fewer fleets than the others (read from ``fleets_used``) is starred and footnoted.
* Panel (b), mode ``published``, type ``slow``: our slow-loss report on slow ramps (ours only; the competitors are
  not matched on this type). Recall +-1 SD, its false alarms per unit-year and its median delay.

Run from the repository root::

    uv run python scripts/fig_pv_types.py

Writes ``paper/figures/pv_types.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
PV_CSV = ROOT / "results" / "split_baselines" / "pv.csv"
CREDIT_CSV = ROOT / "results" / "review" / "F_pv_credit.csv"
STRICT = "new opening required (wind rule)"
OUT_DIR = ROOT / "paper" / "figures"

MM_PER_INCH = 25.4
WIDTH_MM = 90.0
HEIGHT_MM = 110.0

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
FS_TINY = 6.3

# fault kind in F_pv_credit.csv, panel title, our alarm type whose matched rate applies (pv.csv ``type``)
TYPES: tuple[tuple[str, str, str], ...] = (
    ("outage", "Outage (outage alarm)", "outage"),
    ("step", "Lasting step (lasting-loss alarm)", "persistent"),
    ("ramp", "Slow ramp (lasting-loss alarm)", "persistent"),
)
COMPETITORS: tuple[tuple[str, str], ...] = (
    ("rule_xy", "Duration rule"),
    ("peers_leloux", "Peer rule (Leloux), 3 d"),
    ("ali_peer_index", "Ali peer index"),
    ("v2021", "2021 method"),
)
SHORT = {"ali_peer_index": "Ali"}
DY = 0.17  # vertical offset of each marker (and its whisker) from the row line
ROW_TEXT_X = 1.04  # right text column, axes fraction


@dataclass(frozen=True)
class Pair:
    """Recall of ours and of one competitor at the competitor's false-alarm rate."""

    alarm_type: str
    competitor: str
    label: str
    ours: float
    ours_sd: float
    comp: float
    comp_sd: float
    fa_per_unit_year: float


@dataclass(frozen=True)
class Ramp:
    """Our slow-loss report on slow ramps (published setting)."""

    recall: float
    recall_sd: float
    fa_per_unit_year: float
    delay_median: float
    n_faults: int


def read_pairs() -> tuple[list[Pair], list[str]]:
    """Read every ours/competitor pair, in plotting order, and the footnotes for reduced-fleet comparisons."""
    rates = pd.read_csv(PV_CSV)
    rates = rates[(rates["variant"] == "D_split") & (rates["mode"] == "matched") & (rates["method"] == rates["vs"])]
    df = pd.read_csv(CREDIT_CSV, dtype={"fleets_used": str})
    df = df[df["credit_rule"] == STRICT]
    all_fleets = max(df["fleets_used"], key=lambda f: len(f.split(",")))
    pairs: list[Pair] = []
    notes: list[str] = []
    for kind, _, rate_type in TYPES:
        for comp, name in COMPETITORS:
            r = df[(df["kind"] == kind) & (df["vs"] == comp)].iloc[0]
            fa = rates[(rates["type"] == rate_type) & (rates["vs"] == comp)].iloc[0]["fa_per_unit_year"]
            label = name
            if r["fleets_used"] != all_fleets:
                label = f"{name} *"
                missing = sorted(set(all_fleets.split(",")) - set(r["fleets_used"].split(",")))
                note = f"* {SHORT.get(comp, name)}: fleet {r['fleets_used']} only (no match on {', '.join(missing)})"
                if note not in notes:
                    notes.append(note)
            pairs.append(
                Pair(
                    kind,
                    comp,
                    label,
                    float(r["recall_ours_matched"]),
                    float(r["sd_ours_matched"]),
                    float(r["recall_competitor"]),
                    float(r["sd_competitor"]),
                    float(fa),
                )
            )
    return pairs, notes


def read_ramp() -> Ramp:
    """Our slow-ramp result (the ``ours`` row repeats for every ``vs``; all copies are identical)."""
    df = pd.read_csv(PV_CSV)
    rows = df[
        (df["variant"] == "D_split") & (df["mode"] == "published") & (df["type"] == "slow") & (df["method"] == "ours")
    ]
    r = rows.iloc[0]
    return Ramp(
        float(r["recall"]),
        float(r["recall_sd"]),
        float(r["fa_per_unit_year"]),
        float(r["delay_median"]),
        int(r["n_faults"]),
    )


def _whisker(ax: Axes, centre: float, sd: float, y: float, color: str) -> None:
    """A +-1 SD whisker centred on ``centre`` (clipped to [0, 1]), with end caps."""
    lo, hi = max(centre - sd, 0.0), min(centre + sd, 1.0)
    ax.plot([lo, hi], [y, y], color=color, linewidth=0.8, zorder=2, solid_capstyle="butt")
    for x in (lo, hi):
        ax.plot([x, x], [y - 0.07, y + 0.07], color=color, linewidth=0.8, zorder=2)


def _style(ax: Axes) -> None:
    """Recessive axes shared by both panels."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY_DARK)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, labelsize=FS_SMALL, labelcolor=INK)
    ax.tick_params(axis="x", colors=INK_SOFT, labelcolor=INK, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])


def draw_pairs(ax: Axes, pairs: list[Pair]) -> None:
    """Panel (a): ours and the competitor per row, each on its own whisker, matched rate on the right."""
    header_trans = blended_transform_factory(ax.figure.transFigure, ax.transData)
    right_trans = blended_transform_factory(ax.transAxes, ax.transData)
    y = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    for alarm_type, title, _ in TYPES:
        ax.text(0.015, y, title, transform=header_trans, ha="left", va="center", fontsize=FS_MAIN, fontweight="bold")
        y -= 1.0
        for p in (q for q in pairs if q.alarm_type == alarm_type):
            yticks.append(y)
            ylabels.append(p.label)
            _whisker(ax, p.comp, p.comp_sd, y + DY, GREY_EDGE)
            _whisker(ax, p.ours, p.ours_sd, y - DY, ACCENT)
            ax.plot(p.comp, y + DY, "o", ms=4.4, mfc=GREY, mec=GREY_EDGE, mew=0.6, zorder=3)
            ax.plot(p.ours, y - DY, "o", ms=4.4, mfc=ACCENT, mec=ACCENT_EDGE, mew=0.6, zorder=4)
            ax.text(ROW_TEXT_X, y, f"{p.fa_per_unit_year:.2f}", transform=right_trans, ha="left", va="center",
                    fontsize=FS_SMALL, color=INK)  # fmt: skip
            y -= 1.0
        y -= 0.3
    ax.text(ROW_TEXT_X, 0.0, "Matched false\nalarms per\nunit-year", transform=right_trans, ha="left", va="center",
            fontsize=FS_TINY, color=INK_SOFT, linespacing=1.0)  # fmt: skip
    ax.set_yticks(yticks, ylabels)
    ax.set_ylim(y + 0.6, 0.6)
    _style(ax)
    ax.tick_params(axis="x", labelbottom=False)
    handles = [
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=ACCENT, mec=ACCENT_EDGE, mew=0.6, label="Ours"),
        Line2D([], [], marker="o", ls="", ms=4.2, mfc=GREY, mec=GREY_EDGE, mew=0.6, label="Competitor"),
        Line2D([], [], color=INK_SOFT, linewidth=0.8, label="±1 SD"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=FS_SMALL,
              handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1, handlelength=1.4)  # fmt: skip


def draw_ramp(ax: Axes, ramp: Ramp) -> None:
    """Panel (b): our slow-loss report on slow ramps, ours only."""
    header_trans = blended_transform_factory(ax.figure.transFigure, ax.transData)
    right_trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.015, 0.1, "Slow ramp: ours only (slow-loss report, not matched)", transform=header_trans, ha="left",
            va="center", fontsize=FS_MAIN, fontweight="bold")  # fmt: skip
    y = -1.0
    _whisker(ax, ramp.recall, ramp.recall_sd, y, ACCENT)
    ax.plot(ramp.recall, y, "o", ms=4.4, mfc=ACCENT, mec=ACCENT_EDGE, mew=0.6, zorder=4)
    ax.text(ramp.recall - 0.05, y, f"recall {ramp.recall:.3f}, median delay {ramp.delay_median:g} days",
            ha="right", va="center", fontsize=FS_TINY, color=INK_SOFT)  # fmt: skip
    ax.text(ROW_TEXT_X, y, f"{ramp.fa_per_unit_year:.2f}", transform=right_trans, ha="left", va="center",
            fontsize=FS_SMALL, color=INK)  # fmt: skip
    ax.text(ROW_TEXT_X, -0.1, "Report lines\nper unit-year", transform=right_trans, ha="left",
            va="center", fontsize=FS_TINY, color=INK_SOFT, linespacing=1.0)  # fmt: skip
    ax.set_yticks([y], [f"Slow-loss report\n({ramp.n_faults} ramps)"])
    for tick in ax.get_yticklabels():
        tick.set_linespacing(1.0)
    ax.set_ylim(y - 0.6, 0.55)
    _style(ax)
    ax.set_xlabel("Recall (±1 SD), new opening required", fontsize=FS_MAIN, color=INK)


def main() -> None:
    """Render the PV recall chart to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    pairs, notes = read_pairs()
    ramp = read_ramp()
    fig = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    grid = fig.add_gridspec(2, 1, height_ratios=(15.9, 2.15), hspace=0.08)
    ax = fig.add_subplot(grid[0])
    ax_ramp = fig.add_subplot(grid[1], sharex=ax)
    draw_pairs(ax, pairs)
    draw_ramp(ax_ramp, ramp)
    fig.subplots_adjust(left=0.3, right=0.8, bottom=0.17, top=0.93)
    for i, note in enumerate(notes):
        fig.text(0.015, 0.012 + 0.035 * (len(notes) - 1 - i), note, ha="left", va="bottom", fontsize=FS_TINY,
                 color=INK_SOFT)  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "pv_types.pdf")
    fig.savefig(OUT_DIR / "pv_types.png", dpi=300)
    plt.close(fig)
    for p in pairs:
        print(
            f"{p.alarm_type:10s} {p.competitor:15s} ours {p.ours:.3f}+-{p.ours_sd:.3f} "
            f"comp {p.comp:.3f}+-{p.comp_sd:.3f} at {p.fa_per_unit_year:.3f} per unit-year  [{p.label}]"
        )
    print(f"slow ramp: {ramp}")


if __name__ == "__main__":
    main()
