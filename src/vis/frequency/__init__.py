"""vis.frequency - spatial and temporal frequency tuning.

MATLAB equivalent: ``+vis/+frequency``
"""

from vlt.math.bandwidth import bandwidth

from .analysis import spatial_frequency_analysis, temporal_frequency_analysis
from .curves import (
    compute_halfwidth,
    compute_halfwidth_interp,
    dog,
    dog_error,
    movshon2005_cells,
    movshon2005_func,
    rsquared,
)
from .fits import dog_fit, movshon2005_fit

__all__ = [
    "bandwidth",
    "compute_halfwidth",
    "compute_halfwidth_interp",
    "dog",
    "dog_error",
    "dog_fit",
    "movshon2005_cells",
    "movshon2005_fit",
    "movshon2005_func",
    "rsquared",
    "spatial_frequency_analysis",
    "temporal_frequency_analysis",
]
