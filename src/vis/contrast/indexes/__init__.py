"""vis.contrast.indexes - index values of contrast tuning.

MATLAB equivalent: ``+vis/+contrast/+indexes``
"""

from typing import Any

import numpy as np
from vlt.neuro.vision.contrast.indexes import (
    c50interpolated,
    contrastfit2c50,
    contrastfit2saturationindex,
    contrastfit2sensitivity,
    fitindexes,
)
from vlt.neuro.vision.contrast.indexes import (
    contrastfit2relativemaximumgain as _relativemaximumgain,
)

__all__ = [
    "c50interpolated",
    "contrastfit2c50",
    "contrastfit2relativemaximumgain",
    "contrastfit2saturationindex",
    "contrastfit2sensitivity",
    "fitindexes",
]


def contrastfit2relativemaximumgain(contrast: Any, responses: Any) -> tuple[float, float]:
    """The largest slope of the response to contrast, and where it is.

    MATLAB equivalent: ``vis.contrast.indexes.contrastfit2relativemaximumgain``

    The response at 0 contrast is subtracted from the responses, which are
    then divided by the largest. See Heimel et al. 2005 (J Neurophysiology).

    Args:
        contrast: The contrasts, in steps of 1 percent, as fractions or in
            percent.
        responses: The response to each.

    Returns:
        ``(rmg, cvalue)``: the largest slope, per unit of contrast as a
        fraction, and the contrast where it is, in the units of ``contrast``.
        The slope is the one from ``cvalue`` to the next contrast.
    """
    rmg, index = _relativemaximumgain(contrast, responses)
    return rmg, float(np.ravel(contrast)[index])
