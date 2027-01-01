"""ndi.calc.vis - NDI calculators for vision research.

This folder is found by NDI-python's ``ndi.calc`` package. Do not add an
``__init__.py`` to ``src/ndi`` or ``src/ndi/calc``: those belong to NDI-python.

MATLAB equivalent: ``+ndi/+calc/+vis``
"""

from .hartley import hartley
from .speed import speed_tuning, speed_tuning_bootstrap

__all__ = ["hartley", "speed_tuning", "speed_tuning_bootstrap"]
