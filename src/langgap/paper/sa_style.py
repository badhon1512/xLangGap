"""Shared matplotlib style of the paper figures (Times, 8 pt, light grid) and the language order and labels.

Importing this module applies the style to matplotlib."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (re-exported for the figure modules)
from matplotlib import font_manager

LANGS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
LNAME = {"hi-IN": "HI", "bn-BD": "BN", "ur-PK": "UR", "ta-IN": "TA", "te-IN": "TE", "kn-IN": "KN", "ml-IN": "ML"}
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"

for f in ("times.ttf", "timesbd.ttf", "timesi.ttf"):  # Windows Times New Roman, also visible from WSL
    for d in ("/mnt/c/Windows/Fonts", "C:/Windows/Fonts"):
        if (Path(d) / f).exists():
            font_manager.fontManager.addfont(str(Path(d) / f))

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
