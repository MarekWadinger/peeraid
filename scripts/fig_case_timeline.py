"""Module 1.6.7 of the SolarEdge fleet over time, with the alarm openings of each method (double column, text width).

Top panel: the module's yield over the median of its string (dots: daily; line: 7-day median; only days with a
string median of at least 1.5 kWh), from ``results/journal_extras/case_ratio.csv``. After 25 Oct the string median
is below 1.5 kWh on every day (winter), so the ratio is not computed there; the gap is annotated. No line at 1.0 (the
tick marks it); the only reference line is 0.97, the level the 16 Aug marker refers to.
A marker on the line shows 16 Aug 2021, the first day the 7-day ratio is below 0.97; the shaded span is the 60-day
history that no method scores (it ends on 15 Aug). Dotted line (top panel): 5 Aug 2021 (the 2021 paper's
in-sample date), labelled inside the panel so the figure needs no top margin; the history label sits in the empty
top-left of the lower panel, clear of that line.

Lower panel: one row per method with its alarm openings on this module (``results/journal_extras/case_story.csv``);
ours split by alarm type (marker shape) in PeerAID's blue, the 2021 method and the competitors as ticks in their
method colours (``figstyle.METHOD_COLOR``). Each method's first alarm on 1.6.7
(``m167_first_alarm`` in ``results/journal_extras/case_final.csv``, run ``journal_case_final``) is drawn larger and
labelled with its date. The data are unlabelled: descriptive only.

Run from the repository root::

    uv run python scripts/fig_case_timeline.py

Writes ``paper/figures/case_timeline.pdf`` and a 300-dpi ``.png``.
"""

from __future__ import annotations

from pathlib import Path

import figstyle
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[1]
RATIO = ROOT / "results" / "journal_extras" / "case_ratio.csv"
STORY = ROOT / "results" / "journal_extras" / "case_story.csv"
FINAL = ROOT / "results" / "journal_extras" / "case_final.csv"
OUT_DIR = ROOT / "paper" / "figures"

WIDTH_MM = figstyle.TEXT_MM
HEIGHT_MM = 84.0
MM_PER_INCH = figstyle.MM_PER_INCH

OURS = figstyle.METHOD_COLOR["peeraid"]
# Each other method's ticks in its colour across the paper; rows are labelled, so colour only links them.
TICK_COLOR = {
    "v2021": figstyle.METHOD_COLOR["v2021"],
    "rule_xy": figstyle.METHOD_COLOR["duration"],
    "peers_leloux": figstyle.METHOD_COLOR["peer_2d"],
    "ali_peer_index": figstyle.METHOD_COLOR["ali"],
}
GREY = "#c4c3bd"
GREY_EDGE = "#8f8e88"
GREY_DARK = "#6f6e69"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
HIST_FILL = "#ececea"

FS = figstyle.FS
PAPER_2021 = pd.Timestamp("2021-08-05")
RATIO_FIRST = pd.Timestamp("2021-08-16")
HISTORY_ROWS = 60
# (method key, alarm type or None, row label, whether this row carries the method's first-alarm label)
ROWS: list[tuple[str, str | None, str, bool]] = [
    ("ours", "outage", "PeerAID, outage", False),
    ("ours", "persistent", "PeerAID, lasting loss", True),
    ("ours", "data", "PeerAID, data problem", False),
    ("v2021", None, "2021 method", True),
    ("rule_xy", None, "Duration rule\n(Severiano 2026)", True),
    ("peers_leloux", None, "Peer rule\n(Leloux 2014), 2 d", True),
    ("ali_peer_index", None, "Peer index (Ali 2026)", True),
]
MARKER = {"outage": "v", "persistent": "s", "data": "D"}


def _day(value: object) -> pd.Timestamp:
    """The value as a timestamp (not NaT)."""
    t = pd.Timestamp(str(value))
    if not isinstance(t, pd.Timestamp):
        msg = f"not a date: {value!r}"
        raise TypeError(msg)
    return t


def draw_ratio(ax: Axes, ratio: pd.DataFrame) -> None:
    """Top panel: daily and 7-day median ratio of module 1.6.7 to its string median, with the data gap annotated."""
    ax.plot(ratio["date"], ratio["ratio"], ls="none", marker="o", ms=1.4, color=GREY_EDGE, zorder=2)
    ax.plot(ratio["date"], ratio["ratio_7d"], color=INK, lw=1.1, zorder=3)
    ax.axhline(0.97, color=GREY_EDGE, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Ratio to string median", fontsize=FS, color=INK)
    first = ratio.loc[ratio["date"] == RATIO_FIRST, "ratio_7d"]
    if len(first):
        y = float(first.iloc[0])
        ax.plot([RATIO_FIRST], [y], marker="o", ms=3.2, mfc="white", mec=INK, mew=0.8, zorder=4)
        ax.annotate("16 Aug:\n7-day ratio\nfirst below 0.97", xy=(RATIO_FIRST, y), xytext=(RATIO_FIRST - pd.Timedelta(
            days=55), 0.6), fontsize=FS, color=INK, ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": INK_SOFT, "lw": 0.5, "shrinkA": 1, "shrinkB": 2})  # fmt: skip
    last = ratio.dropna(subset=["ratio"])["date"].max()
    end = ratio["date"].max()
    ax.annotate("", xy=(end, 0.82), xytext=(last + pd.Timedelta(days=2), 0.82),
                arrowprops={"arrowstyle": "|-|", "color": INK_SOFT, "lw": 0.6, "mutation_scale": 2.5,
                            "shrinkA": 0, "shrinkB": 0})  # fmt: skip
    mid = last + (end - last) / 2
    ax.text(mid, 0.76, f"no ratio after {last:%-d %b}: string median\nbelow 1.5 kWh every day (winter);\n"
            "module data continue", fontsize=FS, color=INK_SOFT, ha="center", va="top")  # fmt: skip


def draw_events(ax: Axes, story: pd.DataFrame, first: dict[str, pd.Timestamp]) -> None:
    """Lower panel: openings per method and alarm type as event rows; each method's first alarm labelled."""
    for i, (method, kind, label, labelled) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        s = story[story["method"] == method]
        if kind is not None:
            s = s[s["type"] == kind]
        d = pd.to_datetime(s["open"])
        ours = method == "ours"
        if ours:
            ax.scatter(d, [y] * len(d), marker=MARKER[str(kind)], s=22, color=OURS, edgecolor=INK, lw=0.5,
                       zorder=3)  # fmt: skip
        else:
            ax.scatter(d, [y] * len(d), marker="|", s=70, color=TICK_COLOR[method], lw=1.0, zorder=3)
        if labelled and method in first:
            t = first[method]
            if ours:
                ax.scatter([t], [y], marker=MARKER[str(kind)], s=40, color=OURS, edgecolor=INK, lw=0.8, zorder=4)
            else:
                ax.scatter([t], [y], marker="|", s=130, color=TICK_COLOR[method], lw=1.6, zorder=4)
            ax.text(float(mdates.date2num(t)) - 3.5, y, f"first {t:%-d %b}", fontsize=FS, color=INK, ha="right",
                    va="center", zorder=5)  # fmt: skip
        n = len(d)
        noun = "alert" if kind == "persistent" else "alarm"  # the lasting-loss output is an operator alert
        count = f"no {noun}" if n == 0 else f"{n} {noun}{'s' if n != 1 else ''}"
        ax.text(1.005, y, f"{label}: {count}", transform=ax.get_yaxis_transform(), fontsize=FS,
                color=OURS if ours else INK_SOFT, va="center", ha="left", linespacing=1.0)  # fmt: skip
    ax.set_ylim(-0.7, len(ROWS) - 0.3)
    ax.set_yticks([])


def main() -> None:
    """Render the case timeline to PDF and 300-dpi PNG."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )
    figstyle.apply()
    ratio = pd.read_csv(RATIO, parse_dates=["date"])
    story = pd.read_csv(STORY)
    final = pd.read_csv(FINAL)
    first = {str(m): _day(t) for m, t in zip(final["method"], final["m167_first_alarm"], strict=True)}
    for method, t in first.items():
        opens = pd.to_datetime(story.loc[story["method"] == method, "open"])
        if len(opens) and opens.min() != t:
            msg = f"{method}: first alarm {t.date()} in case_final, {opens.min().date()} in case_story"
            raise ValueError(msg)
    hist_end = ratio["date"].iloc[HISTORY_ROWS]
    fig, (a1, a2) = plt.subplots(
        2, 1, sharex=True, figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH),
        gridspec_kw={"height_ratios": [1.0, 1.3], "hspace": 0.08},
    )  # fmt: skip
    draw_ratio(a1, ratio)
    draw_events(a2, story, first)
    for ax in (a1, a2):
        ax.axvspan(ratio["date"].iloc[0], hist_end, color=HIST_FILL, lw=0, zorder=0)
        ax.tick_params(labelsize=FS, colors=INK, length=2.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    figstyle.grid(a1)
    figstyle.grid(a2, "x")
    a1.axvline(PAPER_2021, color=GREY_DARK, lw=0.7, ls=(0, (1, 2)), zorder=2)
    a1.text(PAPER_2021 + pd.Timedelta(days=2), 0.2, "5 Aug: in-sample date\nof the 2021 paper", ha="left",
            va="center", fontsize=FS, color=INK_SOFT)  # fmt: skip
    hist_last = ratio["date"].iloc[HISTORY_ROWS - 1]
    a2.text(ratio["date"].iloc[1], len(ROWS) - 1, f"history (not scored),\nto {hist_last:%-d %b}",
            fontsize=FS, color=INK_SOFT, va="center")  # fmt: skip
    a2.set_xlim(ratio["date"].iloc[0], ratio["date"].iloc[-1])
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    a2.xaxis.set_major_locator(mdates.MonthLocator())
    fig.subplots_adjust(left=0.07, right=0.765, top=0.985, bottom=0.088)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "case_timeline.pdf")
    fig.savefig(OUT_DIR / "case_timeline.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
