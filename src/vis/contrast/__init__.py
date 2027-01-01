"""vis.contrast - contrast tuning: the Naka-Rushton function and its fit.

MATLAB equivalent: ``+vis/+contrast``
"""

from vlt.fit.naka_rushton_func import naka_rushton_func
from vlt.neuro.vision.contrast.naka_rushton_fit import naka_rushton_fit

from . import indexes

__all__ = ["indexes", "naka_rushton_fit", "naka_rushton_func"]
