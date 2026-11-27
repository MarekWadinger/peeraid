"""Shared figure style: the manuscript's text font at caption size, and the exact print widths.

The CEP manuscript (``paper/journal/main.tex``, elsarticle ``5p``, 10 pt) is set in Computer Modern (T1, cm-super).
Figures use Latin Modern Roman, its OpenType twin from the TeX tree, so labels match the text. Sizes follow the
caption (``\\footnotesize``, 8 pt) with 7 pt as the floor. A figure is drawn at the width it is printed at, so LaTeX
does not rescale it and the sizes hold on the page.

Use in a figure script, before the figure is created::

    import figstyle

    figstyle.apply()
    fig = plt.figure(figsize=(figstyle.COLUMN_MM / figstyle.MM_PER_INCH, height_in))
"""

from __future__ import annotations

import subprocess
from typing import Literal

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.axes import Axes

MM_PER_INCH = 25.4
COLUMN_MM = 88.9  # \columnwidth of elsarticle 5p: 252 pt
TEXT_MM = 184.2  # \textwidth of elsarticle 5p: 522 pt
FS = 8.0  # \footnotesize at a 10 pt body: the caption size
FS_SMALL = 7.0  # annotations; nothing smaller
# Okabe-Ito colour-blind-safe palette; main.tex defines the same colours (cb*) for the caption swatches.
# Series also differ by line style or marker, so they read in greyscale and for colour-weak readers.
OKABE = {
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
}
REFERENCE_GREY = "#7f7f7f"  # reference lines only, never a data series
GRID_GREY = "#e6e5e1"


def grid(ax: Axes, axis: Literal["both", "x", "y"] = "both") -> None:
    """Light major grid behind the data, to read values off the axes."""
    ax.grid(axis=axis, which="major", color=GRID_GREY, linewidth=0.5)
    ax.set_axisbelow(True)


# One colour per method in every figure, so a reader who learns it once can follow it; PeerAID's two-day variant
# takes the lighter blue. The two baselines of PeerAID keep one colour each too.
METHOD_COLOR = {
    "peeraid": OKABE["blue"],
    "peeraid_2d": OKABE["skyblue"],
    "peer": OKABE["orange"],
    "peer_2d": OKABE["vermillion"],
    "duration": OKABE["green"],
    "prediction": OKABE["yellow"],
    "v2021": OKABE["purple"],
    "ali": OKABE["black"],
}
BASELINE_COLOR = {"rolling": OKABE["blue"], "protected": OKABE["purple"]}
LM_FILES = ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf", "lmroman10-bolditalic.otf")


def _register_latin_modern() -> None:
    """Add Latin Modern Roman from the TeX tree to matplotlib (no-op when kpsewhich or the files are missing)."""
    for name in LM_FILES:
        try:
            path = subprocess.run(["kpsewhich", name], capture_output=True, text=True, check=False).stdout.strip()
        except FileNotFoundError:
            return
        if path:
            font_manager.fontManager.addfont(path)


def apply() -> None:
    """Set the font family, math font and sizes; call after a script's own ``rcParams`` and before plotting."""
    _register_latin_modern()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": FS,
            "axes.titlesize": FS,
            "axes.labelsize": FS,
            "xtick.labelsize": FS_SMALL,
            "ytick.labelsize": FS_SMALL,
            "legend.fontsize": FS_SMALL,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
