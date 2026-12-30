"""vis.oridir.index - index values of orientation and direction tuning.

MATLAB equivalent: ``+vis/+oridir/+index``. Only part of it is ported; the
bridge file beside this one says what is not, and which functions to call in
``vlt.neuro.vision.oridir.index`` instead.
"""

from .angles import angular_span, normalize_respstruct
from .fitindexes import oridir_fitindexes

__all__ = ["angular_span", "normalize_respstruct", "oridir_fitindexes"]
