"""vis.oridir.cellmap - orientation / direction field plots and cell tables from NDI.

Reads the orientation / direction fits that an NDI session stores for the
cells (ROI elements) of a two-photon imaging field, and shows them: a bar at
each cell's preferred orientation, an arrow for direction-selective cells,
and cumulative histograms of the selectivity indexes.

These are viewers and table readers. They read documents and draw; none of
them computes or stores a result.

Angles are as stored. For the Li et al. (2008) dataset they are compass
degrees relative to the animal: 0 is up, 90 is right.

MATLAB equivalent: ``+vis/+oridir/+cellmap``

Python-specific Notes:
    MATLAB tables are pandas DataFrames with the same column names, and
    MATLAB name/value options are keyword-only arguments under the same
    names. ``probeIndex`` is 0-based (an index into a Python list of
    probes). Figures are matplotlib figures.
"""

from .bootstraps import bootstrapTable, fitParams2indexes, readBinaryDoc
from .plots import (
    angleColors,
    cumulativeHistogram,
    drawBarsAndArrows,
    plotField,
    plotSymbols,
)
from .stacks import exportCellTable, plotStack, plotStackBySubject, stackData
from .tables import (
    assembleFieldTable,
    chooseField,
    epochConditions,
    fieldChoices,
    fieldData,
    fitTable,
    tuningCurveEpochs,
)

__all__ = [
    "angleColors",
    "assembleFieldTable",
    "bootstrapTable",
    "chooseField",
    "cumulativeHistogram",
    "drawBarsAndArrows",
    "epochConditions",
    "exportCellTable",
    "fieldChoices",
    "fieldData",
    "fitParams2indexes",
    "fitTable",
    "plotField",
    "plotStack",
    "plotStackBySubject",
    "plotSymbols",
    "readBinaryDoc",
    "stackData",
    "tuningCurveEpochs",
]
