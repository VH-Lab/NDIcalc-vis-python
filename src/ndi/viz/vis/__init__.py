"""ndi.viz.vis - Compare tuning results across experimental conditions.

Each function takes a table with one row per cell, fits a linear mixed effects
model to several results, and plots the cells of each animal and condition.

MATLAB equivalent: ``+ndi/+viz/+vis``
"""

from .conditions import (
    plot_oridir,
    plot_oridir2,
    plot_respmag,
    plot_sf,
    plot_sf2,
    plot_tf,
    plot_tf2,
)

__all__ = [
    "plot_oridir",
    "plot_oridir2",
    "plot_respmag",
    "plot_sf",
    "plot_sf2",
    "plot_tf",
    "plot_tf2",
]
