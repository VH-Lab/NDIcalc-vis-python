"""vis.speed - speed tuning: responses to spatial and temporal frequency together.

The model is that of Priebe et al. (2006), with the 7 parameters
``[A, zeta, xi, sigma_sf, sigma_tf, sf0, tf0]``. xi is 0 for a cell with
separable spatial and temporal frequency tuning and 1 for a speed-tuned cell.

MATLAB equivalent: ``+vis/+speed``
"""

from vlt.neuro.vision.speed.tuningfunc import tuningfunc

from . import bootstrap
from .curves import extract_tuning_curve, halfpeakcontour, plottuning
from .fits import fit, fit_fullspeed, fit_nospeed, fit_priebe_triplet, speed_nested_f

__all__ = [
    "bootstrap",
    "extract_tuning_curve",
    "fit",
    "fit_fullspeed",
    "fit_nospeed",
    "fit_priebe_triplet",
    "halfpeakcontour",
    "plottuning",
    "speed_nested_f",
    "tuningfunc",
]
