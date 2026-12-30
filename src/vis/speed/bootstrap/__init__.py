"""vis.speed.bootstrap - how certain the speed index xi of a cell is.

MATLAB equivalent: ``+vis/+speed/+bootstrap``
"""

from .coupling import indexes, xi_test
from .fits import fit, resample

__all__ = ["fit", "indexes", "resample", "xi_test"]
