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

import matplotlib as mpl
from matplotlib import font_manager

MM_PER_INCH = 25.4
COLUMN_MM = 88.9  # \columnwidth of elsarticle 5p: 252 pt
TEXT_MM = 184.2  # \textwidth of elsarticle 5p: 522 pt
FS = 8.0  # \footnotesize at a 10 pt body: the caption size
FS_SMALL = 7.0  # annotations; nothing smaller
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
