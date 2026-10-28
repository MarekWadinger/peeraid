"""Protected (frozen-while-alarmed) against rolling 90-day baseline on Hill of Towie (two panels).

(a) Turbine T13, 2018-07-01 to 2018-12-31: the protected baseline stays high above the unit's peer deficit d while
the unit sits at parity with its peers, so the outage rule (x = d - b < -0.5) opens again and again; the rolling
baseline follows d and opens only a few outage alarms (``research/results/hot_false_outages.md``). The title gives
the false alarms: openings outside labelled faults and outside logged non-fault stops.
(b) Turbine T17, 2019-12-15 to 2020-08-10: a labelled fault stop of 106 days; the rolling baseline learns the stop
within ~45 valid days and its outage alarm closes while the fault continues, the protected baseline keeps it open.
Titles state each panel's takeaway with the numbers computed from the data.

Everything comes from the library: the v6 Hill of Towie fold (``hill_of_towie_fault_labels``, history = the first
year), the exempt stops of ``load_hill_of_towie`` (commanded, grid, environment, unavailable), the outage type of
``alarm_types.unit_alarm_episodes`` (final method: outage on the rolling baseline, lasting loss on the protected one;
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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.datasets import EXTERNAL_DIR, HOT_HELDOUT, hill_of_towie_fault_labels, load_hill_of_towie
from anomalydetection.simple_rule import _prepare, _simulate

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
STEM = "baselines_t13"

WIDTH_CM = 19.0
HEIGHT_CM = 7.8
CM_PER_INCH = 2.54

# Palette and sizes of scripts/graphical_abstract.py. Both baselines are ours: orange family, told apart by line
# style and ink (protected: dark, dashed; rolling: orange, solid). Labelled faults are neutral grey.
ACCENT = "#d95926"
ACCENT_EDGE = "#a8401a"
PROT = ("#5a2410", (0, (4.0, 1.6)))
ROLL = (ACCENT, "-")
FAULT_FILL = "#e3e2dd"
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
    """Shade the unit's fault episodes (neutral grey) or hatch its exempt stops; return how many were drawn."""
    rows = frame[(frame["unit"] == unit) & (frame["end"] >= lo) & (frame["onset"] <= hi)]
    for on, en in rows[["onset", "end"]].itertuples(index=False):
        a, z = max(_x(on), _x(lo)), min(_x(en) + 1.0, _x(hi))
        if fault:
            ax.axvspan(a, z, facecolor=FAULT_FILL, linewidth=0, zorder=0)
        else:
            ax.axvspan(a, z, facecolor="none", edgecolor=GREY, hatch="//////", linewidth=0, zorder=0)
    return len(rows)


def _inside(t: pd.Timestamp, frame: pd.DataFrame, unit: str) -> bool:
    """True when day t lies inside one of the unit's episodes (onset to end, inclusive)."""
    rows = frame[frame["unit"] == unit]
    return bool(((rows["onset"] <= t) & (rows["end"] >= t)).any())


def _counts(f: Fleet, frame: pd.DataFrame, unit: str, lo: pd.Timestamp, hi: pd.Timestamp) -> tuple[int, int]:
    """Outage openings in the window and how many are false (outside labelled faults and logged non-fault stops)."""
    o = frame[(frame["unit"] == unit) & (frame["open"] >= lo) & (frame["open"] <= hi)]["open"]
    false = [t for t in o if not _inside(t, f.faults, unit) and not _inside(t, f.exempt, unit)]
    return len(o), len(false)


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
    for b, (color, ls), z in ((f.b_protected, PROT, 3), (f.b_rolling, ROLL, 4)):
        s = b[unit].loc[lo:hi].ffill()
        ax.plot(s.index, s.to_numpy(), color=color, linewidth=1.4, linestyle=ls, zorder=z, dash_capstyle="butt")
        ax.plot(s.index, (s - D_BIG).to_numpy(), color=color, linewidth=0.6, linestyle=(0, (1, 1.2)), zorder=z)
    ax.axhline(0.0, color=GREY_EDGE, linewidth=0.5, zorder=1)
    _style(ax)
    ax.set_xlim(_x(lo), _x(hi) + 1.0)


def _marker(ax: Axes, xs: list[float], yy: float, protected: bool) -> None:
    """Outage-alarm openings: open triangles (protected baseline) or filled triangles (rolling baseline)."""
    color = PROT[0] if protected else ROLL[0]
    ax.plot(xs, np.full(len(xs), yy), linestyle="none", marker="v", markersize=4.2,
            markerfacecolor="white" if protected else color, markeredgecolor=color, markeredgewidth=0.7, zorder=6,
            clip_on=False)  # fmt: skip


def _openings(ax: Axes, f: Fleet, unit: str, lo: pd.Timestamp, hi: pd.Timestamp, y: tuple[float, float]) -> None:
    """Outage-alarm openings as two marker rows, with their counts (alarms in the window, how many false)."""
    for frame, yy, protected in ((f.outage_protected, y[0], True), (f.outage_rolling, y[1], False)):
        o = frame[(frame["unit"] == unit) & (frame["open"] >= lo) & (frame["open"] <= hi)]["open"]
        _marker(ax, [_x(t) for t in o], yy, protected)
        n, n_false = _counts(f, frame, unit, lo, hi)
        ax.text(_x(hi) + 3.0, yy, f"{n} alarms, {n_false} false", fontsize=FS_SMALL, color=INK_SOFT, va="center")


def _intervals(ax: Axes, f: Fleet, unit: str, lo: pd.Timestamp, hi: pd.Timestamp, y: tuple[float, float]) -> None:
    """Open outage alarms as horizontal bars (protected: dark, rolling: orange), long ones with their closing date."""
    for frame, yy, protected in ((f.outage_protected, y[0], True), (f.outage_rolling, y[1], False)):
        color = PROT[0] if protected else ROLL[0]
        o = frame[(frame["unit"] == unit) & (frame["open"] <= hi)]
        o = o[o["close"].isna() | (o["close"] >= lo)]
        for a, z in o[["open", "close"]].itertuples(index=False):
            end = _x(hi) if pd.isna(z) else _x(z)
            ax.plot([max(_x(a), _x(lo)), min(end, _x(hi))], [yy, yy], color=color, linewidth=3.2,
                    solid_capstyle="butt", zorder=5)  # fmt: skip
            _marker(ax, [_x(a)], yy, protected)
            if pd.notna(z) and _x(lo) <= end <= _x(hi) and end - _x(a) >= LONG_DAYS:
                ax.text(end + 3.0, yy, f"closes {_day(z).day} {_day(z):%b}", fontsize=FS_SMALL, color=INK_SOFT,
                        va="center", zorder=7, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6,
                                                     "alpha": 0.85})  # fmt: skip


def _closing(f: Fleet, frame: pd.DataFrame, unit: str, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Timestamp:
    """Closing day of the longest outage alarm of the unit that opens in the window."""
    o = frame[(frame["unit"] == unit) & (frame["open"] >= lo) & (frame["open"] <= hi)].dropna(subset=["close"])
    row = o.loc[(o["close"] - o["open"]).idxmax()]
    return _day(row["close"])


def _months(ax: Axes, fmt: str) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _rows(ax: Axes, rows: tuple[float, float], named: bool) -> None:
    """y ticks of d plus the two alarm rows, labelled like ticks when ``named``."""
    ticks = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    names = ["alarms, $b_{\\mathrm{prot}}$", "alarms, $b_{\\mathrm{roll}}$"] if named else ["", ""]
    ax.set_yticks([*ticks, *rows], [f"{t:.1f}".replace("-", "−") for t in ticks] + names)
    for lab in ax.get_yticklabels()[len(ticks) :]:
        lab.set_color(INK)
    for line in ax.yaxis.get_ticklines()[2 * len(ticks) :]:
        line.set_visible(False)


def _gap(ax: Axes, f: Fleet, unit: str, when: pd.Timestamp) -> None:
    """Annotate the gap between the protected and the rolling baseline on one day (panel a)."""
    bp = float(f.b_protected[unit].loc[:when].ffill().iloc[-1])
    br = float(f.b_rolling[unit].loc[:when].ffill().iloc[-1])
    x = _x(when)
    ax.annotate("", xy=(x, br), xytext=(x, bp), zorder=8,
                arrowprops={"arrowstyle": "<|-|>,head_length=0.25,head_width=0.12", "color": INK, "lw": 0.6,
                            "shrinkA": 0, "shrinkB": 0})  # fmt: skip
    ax.annotate(
        f"protected baseline {bp - br:.2f} above\nthe rolling one: the unit at parity\n"
        "($d$ near 0) keeps crossing its cut",
        xy=(x + 0.8, (bp + br) / 2),
        xytext=(x + 60.0, 1.78),
        ha="right",
        va="center",
        fontsize=FS_SMALL,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK_SOFT, "lw": 0.5, "shrinkA": 1, "shrinkB": 1},
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9},
        zorder=9,
    )


def main() -> None:
    """Render both panels to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.5,
            "hatch.color": GREY,
        }
    )
    f = load_fleet()
    fig = plt.figure(figsize=(WIDTH_CM / CM_PER_INCH, HEIGHT_CM / CM_PER_INCH))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], left=0.105, right=0.985, bottom=0.09, top=0.74, wspace=0.56)
    rows = (-1.38, -1.72)
    for k, (unit, lo, hi) in enumerate((PANEL_A, PANEL_B)):
        ax = fig.add_subplot(gs[0, k])
        _traces(ax, f, unit, lo, hi)
        n_fault = _spans(ax, f.faults, unit, lo, hi, fault=True)
        n_ex = _spans(ax, f.exempt, unit, lo, hi, fault=False)
        ax.set_ylim(-1.86, 2.2)
        _rows(ax, rows, named=k == 0)
        name = unit.split(".")[-1]
        stop = f.exempt[(f.exempt["unit"] == unit) & (f.exempt["end"] >= lo) & (f.exempt["onset"] <= hi)]
        for on in stop["onset"]:
            ax.text(_x(on) + 2.5, 2.12, "logged\nnon-fault stop", fontsize=FS_SMALL - 0.5, color=INK_SOFT,
                    ha="left", va="top", linespacing=0.95)  # fmt: skip
        if k == 0:
            _openings(ax, f, unit, lo, hi, rows)
            _months(ax, "%b %Y")
            _gap(ax, f, unit, _day("2018-11-01"))
            n_p, f_p = _counts(f, f.outage_protected, unit, lo, hi)
            n_r, f_r = _counts(f, f.outage_rolling, unit, lo, hi)
            title = (f"(a) Hill of Towie {name}, {lo:%b}–{hi:%b %Y}:\nprotected baseline {f_p} false outage alarms, "
                     f"rolling {f_r}")  # fmt: skip
            ax.set_ylabel("peer deficit $d$", fontsize=FS_MAIN, color=INK)
            print(f"(a) openings protected {n_p} ({f_p} false), rolling {n_r} ({f_r} false)")
        else:
            _intervals(ax, f, unit, lo, hi, rows)
            _months(ax, "%b")
            flt = f.faults[(f.faults["unit"] == unit) & (f.faults["end"] >= lo) & (f.faults["onset"] <= hi)]
            longest = flt.loc[(flt["end"] - flt["onset"]).idxmax()]
            days = int((longest["end"] - longest["onset"]).days)
            ax.text((_x(longest["onset"]) + _x(longest["end"])) / 2, 0.75, f"labelled fault stop\n{days} days",
                    fontsize=FS_SMALL, color=INK_SOFT, ha="center", va="center")  # fmt: skip
            c_r = _closing(f, f.outage_rolling, unit, lo, hi)
            c_p = _closing(f, f.outage_protected, unit, lo, hi)
            title = (f"(b) Hill of Towie {name}, {days}-day fault stop:\nrolling baseline closes the alarm on "
                     f"{c_r.day} {c_r:%b},\nprotected keeps it to {c_p.day} {c_p:%b}")  # fmt: skip
        ax.text(0.0, 1.03, title, transform=ax.transAxes, fontsize=FS_MAIN, color=INK, ha="left", va="bottom",
                linespacing=1.15)  # fmt: skip
        print(f"{unit} {lo.date()}..{hi.date()}: {n_fault} fault episodes, {n_ex} exempt stops")
    cut = Line2D([], [], color=PROT[0], linewidth=0.6, linestyle=(0, (1, 1.2)))
    cut_r = Line2D([], [], color=ROLL[0], linewidth=0.6, linestyle=(0, (1, 1.2)))
    handles = [
        Line2D([], [], color=GREY_EDGE, linewidth=0.5, marker="o", markersize=1.6),
        (Line2D([], [], color=PROT[0], linewidth=1.4, linestyle=PROT[1]), cut),
        (Line2D([], [], color=ROLL[0], linewidth=1.4, linestyle=ROLL[1]), cut_r),
        Patch(facecolor=FAULT_FILL, linewidth=0),
    ]
    labels = [
        "peer deficit $d$",
        "protected baseline $b_{\\mathrm{prot}}$; dotted: its outage cut $-0.5$",
        "rolling baseline $b_{\\mathrm{roll}}$; dotted: its cut",
        "labelled fault",
    ]
    fig.legend(handles=handles, labels=labels, loc="upper center", ncol=4, frameon=False, fontsize=FS_SMALL,
               bbox_to_anchor=(0.5, 1.0), handlelength=3.2, columnspacing=1.4, labelcolor=INK,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT_DIR / STEM}.pdf and .png")


if __name__ == "__main__":
    main()
