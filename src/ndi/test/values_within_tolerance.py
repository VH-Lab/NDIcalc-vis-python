"""Are two arrays equal, within a tolerance?

MATLAB equivalent: ``+ndi/+test/values_within_tolerance.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["values_within_tolerance"]


def values_within_tolerance(v1: Any, v2: Any, tolerance: float, fieldname: str) -> tuple[bool, str]:
    """Check that two arrays have the same size and nearly the same values.

    MATLAB equivalent: ndi.test.values_within_tolerance

    NaN and infinite values have to be the same in both arrays. All other
    values have to differ by less than the tolerance, so with a tolerance of 0
    even equal arrays do not match, as in MATLAB.

    Args:
        v1: The first array, or a number.
        v2: The second array, or a number.
        tolerance: The tolerance.
        fieldname: The name of the values, for the message.

    Returns:
        ``(b, msg)``: whether the arrays match, and, if they do not, why.

    Example:
        >>> values_within_tolerance([1, 2, 3], [1, 2, 4], 0.5, "myfield")
        (False, 'Differences in arrays of myfield exceed the tolerance provided 0.5')
    """
    v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    if v1.size != v2.size or (v1.size != 1 and v1.shape != v2.shape):
        return False, f"Arrays of {fieldname} are not the same size."
    v1, v2 = v1.ravel(), v2.ravel()
    for name, special in (("NaN", np.isnan), ("Inf", np.isinf)):
        here = special(v1) | special(v2)
        if not np.array_equal(v1[here], v2[here], equal_nan=True):
            return False, f"Arrays of {fieldname} do not have shared {name} indices"
    finite = np.isfinite(v1)
    if finite.any() and not np.max(np.abs(v1[finite] - v2[finite])) < tolerance:
        return (
            False,
            f"Differences in arrays of {fieldname} exceed the tolerance provided {tolerance:.5g}",
        )
    return True, ""
