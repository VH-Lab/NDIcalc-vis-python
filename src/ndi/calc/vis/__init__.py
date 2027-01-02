"""ndi.calc.vis - NDI calculators for vision research.

This folder is found by NDI-python's ``ndi.calc`` package. Do not add an
``__init__.py`` to ``src/ndi`` or ``src/ndi/calc``: those belong to NDI-python.

MATLAB equivalent: ``+ndi/+calc/+vis``
"""

from .contrast import contrast_sensitivity, contrast_tuning
from .frequency import spatial_frequency_tuning, temporal_frequency_tuning
from .hartley import hartley
from .oridir import oridir_tuning
from .speed import speed_tuning, speed_tuning_bootstrap

__all__ = [
    "contrast_sensitivity",
    "contrast_tuning",
    "hartley",
    "oridir_tuning",
    "spatial_frequency_tuning",
    "speed_tuning",
    "speed_tuning_bootstrap",
    "temporal_frequency_tuning",
]
