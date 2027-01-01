"""vis.oridir - orientation and direction selectivity.

MATLAB equivalent: ``+vis/+oridir``
"""

from vlt.neuro.vision.oridir import (
    dirspace2orispace,
    doublegaussianfunc,
    dsi2dirparams,
    osi2oriparams,
    osi2oriparams2,
    rotated_oripref_stats,
    rotatedircurve,
)

from . import cellmap, fit, index, plot

__all__ = [
    "cellmap",
    "dirspace2orispace",
    "doublegaussianfunc",
    "dsi2dirparams",
    "fit",
    "index",
    "osi2oriparams",
    "osi2oriparams2",
    "plot",
    "rotated_oripref_stats",
    "rotatedircurve",
]
