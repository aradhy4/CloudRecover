"""Shared matplotlib style. Colours follow a CVD-validated categorical order (max 3 series per
scatter-type chart); sequential = one blue ramp; diverging = blue <-> red with grey midpoint."""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLOUDY, CLEAR, THIRD = SERIES[0], SERIES[1], SERIES[2]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42b2c"])


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 130, "savefig.bbox": "tight",
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5, "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "text.color": TEXT, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "font.family": "DejaVu Sans",
    })
