"""ndi.calc.vis.test - Compare a document of a calculator with the expected one.

Each function compares the results in two documents field by field, each with a
tolerance of its own, and names the fields that differ. The self-tests of the
calculators do not use them: those have their tolerances in files, which
``ndi.doc_comparison.DocComparison`` reads.

MATLAB equivalent: ``+ndi/+calc/+vis/+test``
"""

from .compare import (
    contrast_tuning_compare_docs,
    contrastsensitivity_calc_compare_docs,
    hartley_reverse_correlation_compare_docs,
    oridir_compare_docs,
    spatial_frequency_tuning_compare_docs,
    speed_tuning_compare_docs,
    temporal_frequency_tuning_compare_docs,
)

__all__ = [
    "contrast_tuning_compare_docs",
    "contrastsensitivity_calc_compare_docs",
    "hartley_reverse_correlation_compare_docs",
    "oridir_compare_docs",
    "spatial_frequency_tuning_compare_docs",
    "speed_tuning_compare_docs",
    "temporal_frequency_tuning_compare_docs",
]
