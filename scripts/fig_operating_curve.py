"""Operating curve of the outage alarm on three wind farms (single column, 9 cm).

Recall of labelled fault episodes against exempt false alarms per turbine-year (log x) while the one-day outage cut
is swept over 62 cuts, 60 log-spaced from 0.06 to 3.0 plus 0.5 and 1.0
(``results/trigger_budget/curves.csv``, the same grid as ``fig_trigger_budget.py``; pooled
curve bold, per-farm curves thin and labelled directly). Competitors at their published settings (pooled) are grey
points, read from ``results/split_baselines/wind.csv`` (variant D_split, mode published) and
``results/eswa2024_reference/wind_published.csv`` (method ``safeband``); the Leloux 1 d point comes from
``results/review/B_on_delay.csv``. Dashed verticals mark the reference rates
0.5, 3.3 and 8 per turbine-year. Our published point (outage cut 0.5) is ringed.

Run from the repository root::

    uv run python scripts/fig_operating_curve.py

Writes ``paper/figures/operating_curve.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[1]
CURVE = ROOT / "results" / "trigger_budget" / "curves.csv"  # same grid as fig_trigger_budget.py
SPLIT = ROOT / "results" / "split_baselines" / "wind.csv"
ONDELAY = ROOT / "results" / "review" / "B_on_delay.csv"
ESWA = ROOT / "results" / "eswa2024_reference" / "wind_published.csv"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 90.0
HEIGHT_MM = 82.0
MM_PER_INCH = 25.4

ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_DARK = "#6f6e69"
GREY_EDGE = "#8f8e88"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

FS = 7.0
FS_SMALL = 6.3
XMIN, XMAX = 0.005, 60.0
# Reference rates per turbine-year; the label row above the axes (axes fraction) where each one is written.
REFERENCE_LEVELS: tuple[tuple[float, str, float], ...] = (
    (0.5, "0.5 component-failure stops", 1.035),
    (3.3, "3.3 onshore failures (spare part)", 1.085),
    (8.0, "8 offshore corrective visits", 1.135),
)
FLEETS = ("hot", "penmanshiel", "kelmarsh")
FLEET_NAMES = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh"}
COMPETITORS = {
    "rule_xy": "Duration rule",
    "peers_leloux": "Peer rule (Leloux), 3 d",
    "leloux_pub": "Peer rule (Leloux), 1 d",
    "v2021": "2021 method",
    "safeband": "ESWA 2024",
}
# (dx, dy) in points and horizontal alignment of each competitor label.
LABEL_OFFSET = {
    "rule_xy": (-5, 0, "right"),
    "peers_leloux": (0, 6, "left"),
    "leloux_pub": (-6, -14, "right"),
    "v2021": (5, 0, "left"),
    "safeband": (0, 6, "center"),
}


def load_curve() -> pd.DataFrame:
    """The one-day outage alarm's swept curve (60 cuts over [0.06, 3]); the cut 0.5 is the published point."""
    c = pd.read_csv(CURVE)
    c = c[(c["kind"] == "curve") & (c["method"] == "ours_1d")]
    c = c.rename(columns={"false_per_turbine_year": "fa_per_unit_year"})
    c["published"] = c["d_big"] == 0.5
    return c


def load_competitors() -> pd.DataFrame:
    """Pooled competitor points (published settings) from the two stored tables."""
    a = pd.read_csv(SPLIT)
    a = a[(a["variant"] == "D_split") & (a["mode"] == "published") & (a["scope"] == "pooled")]
    b = pd.read_csv(ESWA)
    b = b[(b["scope"] == "pooled") & (b["method"] == "safeband")]
    c = pd.read_csv(ONDELAY)  # published per-test peer rule: recall at its own count (review analysis B1)
    c = c[(c["pair"] == "B1 ours_1d vs Leloux n=1 (leloux_pub)") & (c["scope"] == "pooled") & (c["bin"] == "all")]
    c = pd.DataFrame({"method": "leloux_pub", "recall": c["recall_b"], "fa_per_unit_year": c["false_per_unit_year_a"]})
    keep = ["method", "recall", "fa_per_unit_year"]
    out = pd.concat([a[keep], b[keep], c], ignore_index=True)
    return out[out["method"].isin(COMPETITORS)]


def _swept(curve: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Swept points of one scope with a positive false-alarm rate (a log axis has no zero), sorted by rate."""
    g = curve[(curve["scope"] == scope) & ~curve["published"] & (curve["fa_per_unit_year"] > 0)]
    return g.sort_values("fa_per_unit_year")


def draw_reference(ax: Axes) -> None:
    """Dashed verticals, each continued above the axes to its label row and labelled to its left."""
    for level, label, row in REFERENCE_LEVELS:
        ax.axvline(level, color=GREY_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.plot([level, level], [1.0, row], transform=ax.get_xaxis_transform(), color=GREY_EDGE, lw=0.6,
                ls=(0, (3, 2)), clip_on=False)  # fmt: skip
        ax.text(level / 1.06, row, label, transform=ax.get_xaxis_transform(), ha="right", va="center",
                fontsize=FS_SMALL, color=INK_SOFT)  # fmt: skip


def draw(ax: Axes, curve: pd.DataFrame, comp: pd.DataFrame) -> None:
    """Draw the reference rates, the curves and the competitor points."""
    draw_reference(ax)
    for f in FLEETS:
        g = _swept(curve, f)
        ax.plot(g["fa_per_unit_year"], g["recall"], color=ACCENT, lw=0.7, alpha=0.6, zorder=2)
    # Direct farm labels at the low-rate end of each curve.
    ends = {f: _swept(curve, f).iloc[0] for f in FLEETS}
    ax.annotate(FLEET_NAMES["kelmarsh"], (ends["kelmarsh"]["fa_per_unit_year"], ends["kelmarsh"]["recall"]),
                xytext=(0, 4), textcoords="offset points", fontsize=FS_SMALL, color=ACCENT_EDGE, ha="left")  # fmt: skip
    pen = ends["penmanshiel"]
    ax.annotate(FLEET_NAMES["penmanshiel"], (pen["fa_per_unit_year"], pen["recall"]), xytext=(-2, -9),
                textcoords="offset points", fontsize=FS_SMALL, color=ACCENT_EDGE, ha="left")  # fmt: skip
    hot = _swept(curve, "hot")
    hot_mid = hot.iloc[(hot["recall"] - 0.54).abs().argmin()]
    ax.annotate(FLEET_NAMES["hot"], (hot_mid["fa_per_unit_year"], hot_mid["recall"]), xytext=(5, -5),
                textcoords="offset points", fontsize=FS_SMALL, color=ACCENT_EDGE, ha="left")  # fmt: skip

    g = _swept(curve, "pooled")
    pub = curve[(curve["scope"] == "pooled") & curve["published"]]
    pooled = pd.concat([g, pub]).sort_values("fa_per_unit_year")
    ax.plot(pooled["fa_per_unit_year"], pooled["recall"], color=ACCENT, lw=1.8, zorder=3)
    mid = pooled.iloc[(pooled["recall"] - 0.5).abs().argmin()]
    ax.annotate("Ours, pooled", (mid["fa_per_unit_year"], mid["recall"]), xytext=(-5, 1), textcoords="offset points",
                fontsize=FS, color=ACCENT_EDGE, ha="right", va="center", fontweight="bold")  # fmt: skip

    p = pub.iloc[0]
    ax.scatter([p["fa_per_unit_year"]], [p["recall"]], s=42, facecolor="white", edgecolor=ACCENT_EDGE, lw=1.1, zorder=5)
    ax.annotate("outage cut 0.5", (p["fa_per_unit_year"], p["recall"]), xytext=(5, -14), textcoords="offset points",
                fontsize=FS_SMALL, color=ACCENT_EDGE, ha="left")  # fmt: skip

    for r in comp.to_dict("records"):
        x = max(r["fa_per_unit_year"], XMIN * 1.2)
        ax.scatter([x], [r["recall"]], s=22, color=GREY, edgecolor=GREY_DARK, lw=0.5, zorder=4)
        dx, dy, ha = LABEL_OFFSET[r["method"]]
        text = COMPETITORS[r["method"]]
        ax.annotate(text, (x, r["recall"]), xytext=(dx, dy), textcoords="offset points", fontsize=FS_SMALL,
                    color=INK_SOFT, ha=ha, va="bottom" if dy else "center", linespacing=1.1)  # fmt: skip


def main() -> None:
    """Render the operating curve to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )
    curve = load_curve()
    comp = load_competitors()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    ax.set_xscale("log")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(0, 1.0)
    draw(ax, curve, comp)
    ax.set_xlabel("False alarms per turbine-year", fontsize=FS, color=INK)
    ax.set_ylabel("Recall of fault episodes", fontsize=FS, color=INK)
    ax.tick_params(labelsize=FS, colors=INK, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.85)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "operating_curve.pdf")
    fig.savefig(OUT_DIR / "operating_curve.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
