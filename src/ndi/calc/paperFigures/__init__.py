"""ndi.calc.paperFigures - The figures of the calculators paper.

The paper is "A motif for domain-specific analysis applets that are easy to
learn, reuse, test, and to compose into pipelines: application to vision
science". Its example dataset is opened with ``openDataset``; ``plotResults``
plots the stored results of its example cells, ``recomputeResults``
calculates them again, and ``trianglePipeline`` draws the diagram of a
pipeline.

MATLAB equivalent: ``+ndi/+calc/+paperFigures``
"""

# ruff: noqa: N999

from .dataset import exampleCells, findElements, lastHartley, openDataset
from .diagram import triangleNode, trianglePipeline
from .results import plotGrid, plotResults, recomputeResults

__all__ = [
    "exampleCells",
    "findElements",
    "lastHartley",
    "openDataset",
    "plotGrid",
    "plotResults",
    "recomputeResults",
    "triangleNode",
    "trianglePipeline",
]
