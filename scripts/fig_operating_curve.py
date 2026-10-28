"""Operating curve of the outage alarm on three wind farms (single column, 9 cm).

Recall of labelled fault episodes against exempt false alarms per turbine-year (log x) while the outage cut ``d_big``
is swept (``results/journal_extras/operating_curve.csv``; pooled curve bold, per-farm curves thin). Competitors at their
published settings (pooled) are grey points, read from ``results/split_baselines/wind.csv`` (variant D_split, mode
published) and ``results/eswa2024_reference/wind_published.csv``. Dashed verticals mark 0.5, 3.3 and 8 false alarms per
turbine-year (our budget ladder, not a standard). Our published point (``d_big`` 0.5) is ringed.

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
CURVE = ROOT / "results" / "journal_extras" / "operating_curve.csv"
SPLIT = ROOT / "results" / "split_baselines" / "wind.csv"
ESWA = ROOT / "results" / "eswa2024_reference" / "wind_published.csv"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = 90.0
HEIGHT_MM = 70.0
MM_PER_INCH = 25.4

ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"

FS = 7.0
XMIN = 0.03
BUDGETS = (0.5, 3.3, 8.0)
FLEETS = ("hot", "penmanshiel", "kelmarsh")
FLEET_NAMES = {"hot": "Hill of Towie", "penmanshiel": "Penmanshiel", "kelmarsh": "Kelmarsh"}
COMPETITORS = {
    "rule_xy": "rule_xy",
    "peers_leloux": "Leloux",
    "v2021": "2021 method",
    "safeband": "safeband",
    "safeband_deficit": "safeband deficit",
}
LABEL_OFFSET = {
    "rule_xy": (4, 2),
    "peers_leloux": (4, 3),
    "v2021": (0, 6),
    "safeband": (0, 6),
    "safeband_deficit": (4, 4),
}
LABEL_ALIGN = {"v2021": "center", "safeband": "center"}


def load_competitors() -> pd.DataFrame:
    """Pooled competitor points (published settings) from the two stored tables."""
    a = pd.read_csv(SPLIT)
    a = a[(a["variant"] == "D_split") & (a["mode"] == "published") & (a["scope"] == "pooled")]
    b = pd.read_csv(ESWA)
    b = b[(b["scope"] == "pooled") & b["method"].isin(["safeband", "safeband_deficit"])]
    keep = ["method", "recall", "fa_per_unit_year"]
    out = pd.concat([a[a["method"] != "ours_outage_type"][keep], b[keep]], ignore_index=True)
    return out[out["method"].isin(COMPETITORS)]


def draw(ax: Axes, curve: pd.DataFrame, comp: pd.DataFrame) -> None:
    """Draw the budget verticals, the curves and the competitor points."""
    for v in BUDGETS:
        ax.axvline(v, color=GREY_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(v, 1.03, f"{v:g}", ha="center", va="bottom", fontsize=FS, color=INK_SOFT, clip_on=False)
    for f in FLEETS:
        g = curve[(curve["scope"] == f) & ~curve["published"] & (curve["fa_per_unit_year"] > 0)]
        g = g.sort_values("fa_per_unit_year")
        ax.plot(
            g["fa_per_unit_year"],
            g["recall"],
            color=ACCENT,
            lw=0.6,
            alpha=0.55,
            zorder=2,
            label="ours, per farm" if f == FLEETS[0] else None,
        )
    g = curve[(curve["scope"] == "pooled") & (curve["fa_per_unit_year"] > 0)].sort_values("fa_per_unit_year")
    ax.plot(g["fa_per_unit_year"], g["recall"], color=ACCENT, lw=1.8, zorder=3, label="ours, pooled")
    p = curve[(curve["scope"] == "pooled") & curve["published"]].iloc[0]
    ax.scatter([p["fa_per_unit_year"]], [p["recall"]], s=42, facecolor="white", edgecolor=ACCENT_EDGE, lw=1.1, zorder=5)
    ax.annotate(
        r"$d_{big}=0.5$", (p["fa_per_unit_year"], p["recall"]), xytext=(5, -11), textcoords="offset points",
        fontsize=FS, color=ACCENT_EDGE, ha="left",
    )  # fmt: skip
    for r in comp.to_dict("records"):
        x = max(r["fa_per_unit_year"], XMIN * 1.2)
        ax.scatter([x], [r["recall"]], s=22, color=GREY, edgecolor=GREY_DARK, lw=0.5, zorder=4)
        dx, dy = LABEL_OFFSET[r["method"]]
        ax.annotate(
            COMPETITORS[r["method"]], (x, r["recall"]), xytext=(dx, dy), textcoords="offset points", fontsize=FS,
            color=INK_SOFT, ha=LABEL_ALIGN.get(r["method"], "left"),
        )  # fmt: skip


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
    curve = pd.read_csv(CURVE)
    comp = load_competitors()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH))
    draw(ax, curve, comp)
    ax.set_xscale("log")
    ax.set_xlim(XMIN, 35)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("False alarms per turbine-year", fontsize=FS, color=INK)
    ax.set_ylabel("Recall of fault episodes", fontsize=FS, color=INK)
    ax.tick_params(labelsize=FS, colors=INK, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=FS, frameon=False, handlelength=1.5)
    fig.tight_layout(pad=0.3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "operating_curve.pdf")
    fig.savefig(OUT_DIR / "operating_curve.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
