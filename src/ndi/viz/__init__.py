"""ndi.viz - Tables and plots of calculator results.

These are viewers and table readers. They read documents and draw; none of
them stores a result. The subpackages are ``bigtable`` (one table row per cell,
from the calculator documents), ``fun`` (find documents by the purpose of a
stimulus) and ``vis`` (compare conditions).

MATLAB equivalent: ``+ndi/+viz``

Python-specific Notes:
    MATLAB tables are pandas DataFrames with the same column names, and
    MATLAB name/value options are keyword-only arguments under the same names.
"""

from . import bigtable, fun, vis
from .modulation import modulationIndex, selectRowsByModulationIndex
from .sftf import plot_resp_sftf

__all__ = [
    "bigtable",
    "fun",
    "modulationIndex",
    "plot_resp_sftf",
    "selectRowsByModulationIndex",
    "vis",
]
