"""ndi.viz.bigtable - Tables of tuning results, with one row per cell.

``tuning_curve_dir``, ``tuning_curve_sf`` and ``tuning_curve_tf`` make a table
of selected results of the cells of a session. The functions whose names end
in 2 make a table of everything in the documents of the calculators, with the
column names of ``ndi.document.to_table``.

MATLAB equivalent: ``+ndi/+viz/+bigtable``

Python-specific Notes:
    MATLAB structures are dicts and tables are pandas DataFrames, with the
    same names. Arrays that MATLAB stores as text (``x_values``, ...) are the
    same text here.
"""

from .curves import (
    tuning_curve,
    tuning_curve2,
    tuning_curve_dir,
    tuning_curve_dir2,
    tuning_curve_sf,
    tuning_curve_sf2,
    tuning_curve_struct,
    tuning_curve_tf,
    tuning_curve_tf2,
)
from .structs import contrast_struct, dir_struct, element_struct, freq_struct
from .tables import element_subject, prependvarnames, stimtunefitT2features, tc_table

__all__ = [
    "contrast_struct",
    "dir_struct",
    "element_struct",
    "element_subject",
    "freq_struct",
    "prependvarnames",
    "stimtunefitT2features",
    "tc_table",
    "tuning_curve",
    "tuning_curve2",
    "tuning_curve_dir",
    "tuning_curve_dir2",
    "tuning_curve_sf",
    "tuning_curve_sf2",
    "tuning_curve_struct",
    "tuning_curve_tf",
    "tuning_curve_tf2",
]
