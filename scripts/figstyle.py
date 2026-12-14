"""Shared figure style: the manuscript's text font at caption size, and the exact print widths.

The ISA Transactions manuscript (``paper/journal/main.tex``, elsarticle ``preprint,12pt``) is set in Times (mathptmx).
Figures use TeX Gyre Termes, an OpenType Times from the TeX tree, so labels match the text. Sizes follow the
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
COLUMN_MM = 88.9  # single-column figures: 3.5 in, printed at natural width
TEXT_MM = 137.0  # \textwidth of elsarticle preprint: 390 pt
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
SERIF_FILES = (
    "texgyretermes-regular.otf",
    "texgyretermes-bold.otf",
    "texgyretermes-italic.otf",
    "texgyretermes-bolditalic.otf",
)


def _register_serif() -> None:
    """Add TeX Gyre Termes from the TeX tree to matplotlib (no-op when kpsewhich or the files are missing)."""
    for name in SERIF_FILES:
        try:
            path = subprocess.run(["kpsewhich", name], capture_output=True, text=True, check=False).stdout.strip()
        except FileNotFoundError:
            return
        if path:
            font_manager.fontManager.addfont(path)


def apply() -> None:
    """Set the font family, math font and sizes; call after a script's own ``rcParams`` and before plotting."""
    _register_serif()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",  # Times-like maths, as mathptmx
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
