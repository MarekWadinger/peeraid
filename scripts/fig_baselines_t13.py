"""Protected (frozen-while-alarmed) against rolling 90-day baseline on Hill of Towie (two panels).

(a) Turbine T13, 2018-07-01 to 2018-12-31: the protected baseline drifts far above the unit's peer deficit d while
the unit sits at parity with its peers, so the outage rule (x = d - b < -0.5) opens again and again; the rolling
baseline follows d and opens only a few outage alarms (``research/results/hot_false_outages.md``).
(b) Turbine T17, 2019-12-15 to 2020-08-10: a labelled fault stop of 106 days; the rolling baseline learns the stop
within ~45 valid days and its outage alarm closes while the fault continues, the protected baseline keeps it open.

Everything comes from the library: the v6 Hill of Towie fold (``hill_of_towie_fault_labels``, history = the first
year), the exempt stops of ``load_hill_of_towie`` (commanded, grid, environment, unavailable), the outage type of
``alarm_types.unit_alarm_episodes`` (option A: outage on the rolling baseline, persistent on the protected one;
d_big 0.5, d_small 0.05, n 7, W 90) and the two baselines of ``simple_rule``.

Run from the repository root::

    uv run python scripts/fig_baselines_t13.py

Writes ``paper/figures/baselines_t13.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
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
from anomalydetection.datasets import EXTERNAL_DIR, HOT_HELDOUT, hill_of_towie_fault_labels, load_hill_of_towie
from anomalydetection.simple_rule import _prepare, _simulate

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
STEM = "baselines_t13"

WIDTH_CM = 19.0
HEIGHT_CM = 6.6
CM_PER_INCH = 2.54

# Palette and sizes of scripts/graphical_abstract.py: one accent (ours / real faults), greys for the rest.
ACCENT = "#d95926"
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
LONG_DAYS = 20
"""Outage alarms at least this long get their closing date written next to the bar (panel b)."""
EXEMPT_CLASSES = ("commanded", "grid", "environment", "unavailable")
HOT_ROOTS = (([2016, 2017, 2018, 2019], EXTERNAL_DIR / HOT_HELDOUT), ([2020, 2021, 2022, 2023, 2024], EXTERNAL_DIR))


def _day(value: str | date | np.datetime64) -> pd.Timestamp:
    """A pandas timestamp that is not NaT."""
    t = pd.Timestamp(value)
    if not isinstance(t, pd.Timestamp):
        msg = f"not a date: {value!r}"
        raise TypeError(msg)
    return t


def _x(t: str | date | np.datetime64) -> float:
    """Matplotlib date number (days) of a timestamp."""
    return float(mdates.date2num(_day(t)))


PANEL_A = ("hot.T13", _day("2018-07-01"), _day("2018-12-31"))
PANEL_B = ("hot.T17", _day("2019-12-15"), _day("2020-08-10"))


@dataclass(frozen=True)
class Fleet:
    """Hill of Towie v6 fold with both baselines and the outage episodes under each."""

    d: pd.DataFrame
    """Peer deficit d (day x unit), low-energy gate on; NaN = no residual."""
    b_protected: pd.DataFrame
    b_rolling: pd.DataFrame
    outage_protected: pd.DataFrame
    outage_rolling: pd.DataFrame
    faults: pd.DataFrame
    exempt: pd.DataFrame


def load_fleet() -> Fleet:
    """Load the v6 Hill of Towie fold and run the outage type under the protected and the rolling baseline."""
    labels = hill_of_towie_fault_labels()
    X = labels.X
    hist_end = X.index[0] + pd.DateOffset(years=1)
    hist, mon = X.loc[X.index < hist_end], X.loc[X.index >= hist_end]
    r, n_hist = _prepare(hist, mon, D_BIG, D_SMALL, GROUPS, "Values")
    arr = r.to_numpy(dtype=float)
    base = {}
    for freeze in (True, False):
        b = _simulate(arr, n_hist, WINDOW, D_BIG, D_SMALL, N_PERSIST, freeze=freeze)[3]
        base[freeze] = pd.DataFrame(b, index=r.index, columns=r.columns)
    protected = unit_alarm_episodes(
        hist, mon, window=WINDOW, d_big=D_BIG, d_small=D_SMALL, n=N_PERSIST, groups=GROUPS, baseline="frozen"
    )
    option_a = unit_alarm_episodes(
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
    events = pd.concat([load_hill_of_towie(years=y, root=root)[1] for y, root in HOT_ROOTS], ignore_index=True)
    return Fleet(
        d=r,
        b_protected=base[True],
        b_rolling=base[False],
        outage_protected=protected[protected["type"] == "outage"],
        outage_rolling=option_a[option_a["type"] == "outage"],
        faults=labels.episodes,
        exempt=events[events["cls"].isin(EXEMPT_CLASSES)],
    )


def _spans(ax: Axes, frame: pd.DataFrame, unit: str, lo: pd.Timestamp, hi: pd.Timestamp, fault: bool) -> int:
    """Shade the unit's fault episodes (accent tint) or hatch its exempt stops; return how many were drawn."""
    rows = frame[(frame["unit"] == unit) & (frame["end"] >= lo) & (frame["onset"] <= hi)]
    for on, en in rows[["onset", "end"]].itertuples(index=False):
        a, z = max(_x(on), _x(lo)), min(_x(en) + 1.0, _x(hi))
        if fault:
            ax.axvspan(a, z, facecolor=ACCENT, alpha=0.16, linewidth=0, zorder=0)
        else:
            ax.axvspan(a, z, facecolor="none", edgecolor=GREY, hatch="//////", linewidth=0, zorder=0)
    return len(rows)


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY_EDGE)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_SOFT, labelsize=FS_SMALL, width=0.6, length=2.5)
    ax.grid(axis="y", color=GREY, linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)


def _traces(ax: Axes, f: Fleet, unit: str, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
    d = f.d[unit].loc[lo:hi]
    ax.plot(d.index, d.to_numpy(), color=GREY_EDGE, linewidth=0.5, zorder=2)
    ax.plot(d.index, d.to_numpy(), linestyle="none", marker="o", markersize=1.1, color=GREY_EDGE, zorder=2)
    for b, color, z in ((f.b_protected, GREY_DARK, 3), (f.b_rolling, ACCENT, 4)):
        s = b[unit].loc[lo:hi].ffill()
        ax.plot(s.index, s.to_numpy(), color=color, linewidth=1.4, zorder=z, solid_capstyle="round")
        ax.plot(s.index, (s - D_BIG).to_numpy(), color=color, linewidth=0.7, linestyle=(0, (2, 1.5)), zorder=z)
    ax.axhline(0.0, color=GREY_EDGE, linewidth=0.5, zorder=1)
    _style(ax)
    ax.set_xlim(_x(lo), _x(hi) + 1.0)


def _openings(ax: Axes, f: Fleet, unit: str, lo: pd.Timestamp, hi: pd.Timestamp, y: tuple[float, float]) -> None:
    """Outage-alarm openings as two marker rows (protected baseline: grey; rolling baseline: accent)."""
    for frame, color, edge, yy in (
        (f.outage_protected, GREY, GREY_EDGE, y[0]),
        (f.outage_rolling, ACCENT, ACCENT_EDGE, y[1]),
    ):
        o = frame[(frame["unit"] == unit) & (frame["open"] >= lo) & (frame["open"] <= hi)]["open"]
        ax.plot([_x(t) for t in o], np.full(len(o), yy), linestyle="none", marker="v", markersize=4.2, color=color,
                markeredgecolor=edge, markeredgewidth=0.4, zorder=5, clip_on=False)  # fmt: skip
        ax.text(_x(hi) + 2.0, yy, f"{len(o)}", fontsize=FS_SMALL, color=INK_SOFT, va="center")


def _intervals(ax: Axes, f: Fleet, unit: str, lo: pd.Timestamp, hi: pd.Timestamp, y: tuple[float, float]) -> None:
    """Open outage alarms as horizontal bars (protected: grey; rolling: accent)."""
    for frame, color, edge, yy in (
        (f.outage_protected, GREY, GREY_EDGE, y[0]),
        (f.outage_rolling, ACCENT, ACCENT_EDGE, y[1]),
    ):
        o = frame[(frame["unit"] == unit) & (frame["open"] <= hi)]
        o = o[o["close"].isna() | (o["close"] >= lo)]
        for a, z in o[["open", "close"]].itertuples(index=False):
            end = _x(hi) if pd.isna(z) else _x(z)
            ax.plot([max(_x(a), _x(lo)), min(end, _x(hi))], [yy, yy], color=color, linewidth=3.2,
                    solid_capstyle="butt", zorder=5)  # fmt: skip
            ax.plot([_x(a)], [yy], marker="v", markersize=4.2, color=color, markeredgecolor=edge, markeredgewidth=0.4,
                    linestyle="none", zorder=6)  # fmt: skip
            if pd.notna(z) and _x(lo) <= end <= _x(hi) and end - _x(a) >= LONG_DAYS:
                ax.text(end + 3.0, yy, f"closes {_day(z).day} {_day(z):%b}", fontsize=FS_SMALL, color=INK_SOFT,
                        va="center", zorder=7, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6,
                                                     "alpha": 0.85})  # fmt: skip


def _months(ax: Axes, fmt: str) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def main() -> None:
    """Render both panels to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.5,
        }
    )
    f = load_fleet()
    fig = plt.figure(figsize=(WIDTH_CM / CM_PER_INCH, HEIGHT_CM / CM_PER_INCH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], left=0.07, right=0.985, bottom=0.12, top=0.80, wspace=0.16)
    row_a = (-1.32, -1.52)
    for k, (unit, lo, hi) in enumerate((PANEL_A, PANEL_B)):
        ax = fig.add_subplot(gs[0, k])
        _traces(ax, f, unit, lo, hi)
        n_fault = _spans(ax, f.faults, unit, lo, hi, fault=True)
        n_ex = _spans(ax, f.exempt, unit, lo, hi, fault=False)
        if k == 0:
            _openings(ax, f, unit, lo, hi, row_a)
            _months(ax, "%b %Y")
        else:
            _intervals(ax, f, unit, lo, hi, row_a)
            _months(ax, "%b")
        ax.set_ylim(-1.62, 1.4)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        if k == 0:
            ax.set_ylabel("peer deficit $d$", fontsize=FS_MAIN, color=INK)
        name = unit.split(".")[-1]
        tag = "(a)" if k == 0 else "(b)"
        ax.text(0.0, 1.02, f"{tag} {name}, {lo.day} {lo:%b %Y} to {hi.day} {hi:%b %Y}", transform=ax.transAxes,
                fontsize=FS_MAIN, color=INK, ha="left", va="bottom")  # fmt: skip
        print(f"{tag} {unit} {lo.date()}..{hi.date()}: {n_fault} fault episodes, {n_ex} exempt stops")
    handles = [
        Line2D([], [], color=GREY_EDGE, linewidth=0.5, marker="o", markersize=1.6, label="peer deficit $d$"),
        Line2D([], [], color=GREY_DARK, linewidth=1.4, label="protected baseline"),
        Line2D([], [], color=ACCENT, linewidth=1.4, label="rolling 90-day baseline"),
        Line2D([], [], color=INK_SOFT, linewidth=0.7, linestyle=(0, (2, 1.5)), label="outage cut $b-0.5$"),
        Line2D([], [], linestyle="none", marker="v", markersize=4.2, color=GREY, markeredgecolor=GREY_EDGE,
               label="outage alarm, protected"),
        Line2D([], [], linestyle="none", marker="v", markersize=4.2, color=ACCENT, markeredgecolor=ACCENT_EDGE,
               label="outage alarm, rolling"),
        Patch(facecolor=ACCENT, alpha=0.16, linewidth=0, label="labelled fault"),
        Patch(facecolor="none", edgecolor=GREY, hatch="//////", linewidth=0, label="exempt stop"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=FS_SMALL,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.6, labelcolor=INK)  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_DIR / STEM}.pdf and .png")


if __name__ == "__main__":
    main()
