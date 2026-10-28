"""Masking by a single combined alarm state: a real Hill of Towie example (stacked timelines).

The v6 simple rule (``simple_rule``) keeps one alarm state per unit for outage and persistent loss together. When a
persistent-loss alarm is already open at the onset of a labelled fault, no new combined alarm can open, so the fault
gets no ticket. The outage type (``alarm_types.unit_alarm_episodes``, final method: outage on the rolling 90-day
baseline, lasting loss on the protected one; d_big 0.5, d_small 0.05, n 7) has its own state and opens at the fault.

The example is picked programmatically in the counting of ``experiments/types_diag.py``: the first labelled fault
(by onset) of the v6 Hill of Towie fold with no new combined opening between its onset and 2 days after its end, while
a combined alarm opened before the onset is still open at the onset and an outage-type alarm opens in that span.
Labelled fault episodes that touch (the next starts within a day of the previous end) are drawn as one stop.

Run from the repository root::

    uv run python scripts/fig_masking.py

Writes ``paper/figures/masking.pdf`` and a 300-dpi ``.png`` and prints the turbine and dates used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.datasets import hill_of_towie_fault_labels
from anomalydetection.simple_rule import _prepare, simple_rule_episodes

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
STEM = "masking"

WIDTH_CM = 19.0
HEIGHT_CM = 6.8
CM_PER_INCH = 2.54

# Palette and sizes of scripts/graphical_abstract.py: orange for our outage alarm only, neutral greys for the labelled
# fault and dark ink for the earlier single rule.
ACCENT = "#d95926"
FAULT_FILL = "#e3e2dd"
ACCENT_EDGE = "#a8401a"
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
FS_MAIN = 7.5
FS_SMALL = 7.0

WINDOW = 90
D_BIG = 0.5
D_SMALL = 0.05
N_PERSIST = 7
GROUPS = "string"
GRACE = pd.Timedelta(days=2)
"""An alarm opening up to this long after the fault end still counts for the fault."""
MIN_HISTORY_DAYS = 30
"""A unit is monitored when it has this many valid history days (as in the bench context)."""
PAD_BEFORE = pd.Timedelta(days=12)
PAD_AFTER = pd.Timedelta(days=21)


def _day(value: object) -> pd.Timestamp:
    """The value as a timestamp (not NaT)."""
    if isinstance(value, pd.Timestamp):
        return value
    msg = f"not a date: {value!r}"
    raise TypeError(msg)


def _x(t: object) -> float:
    """Matplotlib date number (days) of a timestamp."""
    return float(mdates.date2num(_day(t)))


@dataclass(frozen=True)
class Example:
    """The masked fault and everything drawn around it."""

    unit: str
    onset: pd.Timestamp
    end: pd.Timestamp
    covering_open: pd.Timestamp
    covering_close: pd.Timestamp | None
    covering_rule: str
    outage_open: pd.Timestamp
    d: pd.Series
    combined: pd.DataFrame
    outage: pd.DataFrame
    faults: pd.DataFrame


def _is_open_at(ep: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    return (ep["open"] < day) & (ep["close"].isna() | (ep["close"] > day))


def find_example() -> Example:
    """First labelled fault masked by an open combined alarm and caught by a new outage-type opening."""
    labels = hill_of_towie_fault_labels()
    X = labels.X
    hist_end = X.index[0] + pd.DateOffset(years=1)
    hist, mon = X.loc[X.index < hist_end], X.loc[X.index >= hist_end]
    combined = simple_rule_episodes(hist, mon, window=WINDOW, d_big=D_BIG, d_small=D_SMALL, n=N_PERSIST, groups=GROUPS)
    types = unit_alarm_episodes(
        hist,
        mon,
        window=WINDOW,
        d_big=D_BIG,
        d_small=D_SMALL,
        n=N_PERSIST,
        groups=GROUPS,
        outage_baseline="rolling",
        persistent_baseline="frozen",
    )
    outage = types[types["type"] == "outage"]
    r, _ = _prepare(hist, mon, D_BIG, D_SMALL, GROUPS, "Values")
    n_valid = hist["Values"].notna().sum()
    units = set(n_valid.index[n_valid >= MIN_HISTORY_DAYS])
    ep = labels.episodes
    scored = ep[ep["unit"].isin(units) & (ep["onset"] >= hist_end)].sort_values(["onset", "unit"])
    for u, on, en in scored[["unit", "onset", "end"]].itertuples(index=False):
        c = combined[combined["unit"] == u]
        if ((c["open"] >= on) & (c["open"] <= en + GRACE)).any():
            continue
        cover = c[_is_open_at(c, on)]
        o = outage[(outage["unit"] == u) & (outage["open"] >= on) & (outage["open"] <= en + GRACE)]
        if len(cover) and len(o):
            row = cover.iloc[-1]
            close = None if pd.isna(row["close"]) else _day(row["close"])
            return Example(
                unit=str(u), onset=on, end=en, covering_open=row["open"], covering_close=close,
                covering_rule=str(row["rule"]), outage_open=o["open"].min(), d=r[u],
                combined=c, outage=outage[outage["unit"] == u], faults=ep[ep["unit"] == u],
            )  # fmt: skip
    msg = "no masked fault found"
    raise RuntimeError(msg)


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY_EDGE)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_SOFT, labelsize=FS_SMALL, width=0.6, length=2.5)


def _bars(ax: Axes, frame: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp, y: float, color: str, edge: str) -> None:
    """Open alarm intervals as bars, openings inside the window as triangles."""
    f = frame[(frame["open"] <= hi) & (frame["close"].isna() | (frame["close"] >= lo))]
    for a, z in f[["open", "close"]].itertuples(index=False):
        end = _x(hi) if pd.isna(z) else _x(z)
        ax.plot([max(_x(a), _x(lo)), min(end, _x(hi))], [y, y], color=color, linewidth=4.0, solid_capstyle="butt",
                zorder=3)  # fmt: skip
        if a >= lo:
            ax.plot([_x(a)], [y + 0.36], marker="v", markersize=4.2, color=color, markeredgecolor=edge,
                    markeredgewidth=0.4, linestyle="none", zorder=4)  # fmt: skip


def main() -> None:
    """Find the example, print it and render the figure to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    ex = find_example()
    lo = _day(min(ex.covering_open, ex.onset) - PAD_BEFORE)
    hi = _day(ex.end + PAD_AFTER)
    print(
        f"turbine {ex.unit.split('.')[-1]}: fault {ex.onset.date()}..{ex.end.date()}; combined alarm "
        f"({ex.covering_rule} rule) open {ex.covering_open.date()}.."
        f"{ex.covering_close.date() if ex.covering_close is not None else 'end'}; "
        f"outage-type opening {ex.outage_open.date()}; window {lo.date()}..{hi.date()}"
    )
    fig = plt.figure(figsize=(WIDTH_CM / CM_PER_INCH, HEIGHT_CM / CM_PER_INCH))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], left=0.135, right=0.985, bottom=0.10, top=0.88, hspace=0.1)
    ax_d = fig.add_subplot(gs[0])
    ax_t = fig.add_subplot(gs[1], sharex=ax_d)

    d = ex.d.loc[lo:hi]
    ax_d.plot(d.index, d.to_numpy(), color=GREY_EDGE, linewidth=0.6, zorder=2)
    ax_d.plot(d.index, d.to_numpy(), linestyle="none", marker="o", markersize=1.6, color=GREY_EDGE, zorder=2)
    ax_d.axhline(0.0, color=GREY_EDGE, linewidth=0.5, zorder=1)
    ax_d.set_ylim(-1.15, max(0.6, float(np.nanmax(d.to_numpy())) + 0.1) + 0.25)
    ax_d.set_ylabel("peer deficit $d$", fontsize=FS_MAIN, color=INK)
    ax_d.grid(axis="y", color=GREY, linewidth=0.3, alpha=0.6)
    _style(ax_d)
    ax_d.tick_params(labelbottom=False)

    rows = {"labelled fault": 2.0, "combined alarm\n(earlier single rule)": 1.0, "outage alarm (ours)": 0.0}
    y_fault, y_comb, y_out = rows.values()
    f = ex.faults[(ex.faults["end"] >= lo) & (ex.faults["onset"] <= hi)].sort_values("onset")
    spans: list[list[pd.Timestamp]] = []
    for on, en in f[["onset", "end"]].itertuples(index=False):
        if spans and on <= spans[-1][1] + pd.Timedelta(days=1):
            spans[-1][1] = max(spans[-1][1], en)
        else:
            spans.append([on, en])
    for on, en in spans:
        a, z = max(_x(on), _x(lo)), min(_x(en) + 1.0, _x(hi))
        for ax in (ax_d, ax_t):
            ax.axvspan(a, z, facecolor=FAULT_FILL, linewidth=0, zorder=0)
        ax_t.plot([a, z], [y_fault] * 2, color=GREY_EDGE, linewidth=4.0, solid_capstyle="butt", zorder=3)
    _bars(ax_t, ex.combined, lo, hi, y_comb, INK_SOFT, INK)
    _bars(ax_t, ex.outage, lo, hi, y_out, ACCENT, ACCENT_EDGE)
    onset = _x(ex.onset)
    for ax in (ax_d, ax_t):
        ax.axvline(onset, color=INK_SOFT, linewidth=0.6, linestyle=(0, (2, 1.5)), zorder=1)
    top = max(0.6, float(np.nanmax(d.to_numpy())) + 0.1)
    ax_d.text(onset - 0.5, top - 0.06, f"fault starts {ex.onset.day} {ex.onset:%b}", fontsize=FS_SMALL, color=INK,
              ha="right", va="top")  # fmt: skip
    ax_t.set_ylim(-0.5, 2.6)
    ax_t.set_yticks(list(rows.values()), list(rows.keys()))
    ax_t.tick_params(axis="y", length=0)
    _style(ax_t)
    ax_t.spines["left"].set_visible(False)
    ax_t.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_t.set_xlim(_x(lo), _x(hi))
    ax_d.text(0.005, 0.97, f"Hill of Towie {ex.unit.split('.')[-1]}, {lo:%b}–{hi:%b %Y}: the earlier single rule "
              "gives this fault no ticket, the outage alarm opens on its first day", transform=ax_d.transAxes,
              fontsize=FS_MAIN, color=INK, ha="left", va="top")  # fmt: skip
    ax_t.text(_x(lo) + 0.5, y_fault + 0.05, "earlier single rule: one alarm state per unit\nfor outage and "
              "lasting loss together", fontsize=FS_SMALL, color=INK_SOFT, va="center", ha="left",
              linespacing=1.0)  # fmt: skip
    note = 0.75
    ax_t.text(onset + note, y_comb + 0.36, "already open: no new alarm", fontsize=FS_SMALL,
              color=INK_SOFT, va="center")  # fmt: skip
    ax_t.text(onset + note, y_out + 0.36, "new alarm at the fault", fontsize=FS_SMALL,
              color=INK_SOFT, va="center")  # fmt: skip

    handles = [
        Line2D([], [], color=GREY_EDGE, linewidth=0.6, marker="o", markersize=1.6, label="peer deficit $d$"),
        Patch(facecolor=FAULT_FILL, linewidth=0, label="labelled fault"),
        Line2D([], [], color=INK_SOFT, linewidth=4.0, label="combined alarm open"),
        Line2D([], [], color=ACCENT, linewidth=4.0, label="outage alarm open"),
        Line2D([], [], linestyle="none", marker="v", markersize=4.2, color=INK_SOFT, markeredgecolor=INK,
               markeredgewidth=0.6, label="new alarm (ticket)"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=FS_SMALL,
               bbox_to_anchor=(0.57, 1.0), handlelength=2.0, columnspacing=1.8, labelcolor=INK)  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_DIR / STEM}.pdf and .png")


if __name__ == "__main__":
    main()
