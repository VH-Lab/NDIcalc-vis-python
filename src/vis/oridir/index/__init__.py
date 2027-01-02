"""vis.oridir.index - index values of orientation and direction tuning.

Angles are in degrees.

MATLAB equivalent: ``+vis/+oridir/+index``
"""

from vlt.neuro.vision.oridir.index import (
    compute_circularvariance,
    compute_dircircularvariance,
    compute_directionindex,
    compute_directionsignificancedotproduct,
    compute_dirvecconstrainedori,
    compute_dirvecdotorivec,
    compute_halfwidth,
    compute_orientationindex,
    compute_orientationvector,
    compute_tuningwidth,
    fit2fitdi,
    fit2fitdibr,
    fit2fitdibr_orig,
    fit2fitdidiffsum,
    fit2fitdr_angle,
    fit2fitoi,
    fit2fitoidiffsum,
    fit2null,
    fit2orth,
    fit2pref,
)
from vlt.neuro.vision.oridir.index import oridir_fitindexes as oridir_fitindexes_classic

from .angles import angular_span, normalize_respstruct
from .fitindexes import oridir_fitindexes
from .vectorindexes import compute_fwhh, oridir_vectorindexes

__all__ = [
    "angular_span",
    "compute_circularvariance",
    "compute_dircircularvariance",
    "compute_directionindex",
    "compute_directionsignificancedotproduct",
    "compute_dirvecconstrainedori",
    "compute_dirvecdotorivec",
    "compute_fwhh",
    "compute_halfwidth",
    "compute_orientationindex",
    "compute_orientationvector",
    "compute_tuningwidth",
    "fit2fitdi",
    "fit2fitdibr",
    "fit2fitdibr_orig",
    "fit2fitdidiffsum",
    "fit2fitdr_angle",
    "fit2fitoi",
    "fit2fitoidiffsum",
    "fit2null",
    "fit2orth",
    "fit2pref",
    "normalize_respstruct",
    "oridir_fitindexes",
    "oridir_fitindexes_classic",
    "oridir_vectorindexes",
]
