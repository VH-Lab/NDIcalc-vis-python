"""Directions of motion relative to the nose.

MATLAB equivalent: ``+vis/vector2nasaltemporal.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["vector2nasaltemporal"]


def vector2nasaltemporal(v_in: Any, viewing_eye: str | int | bool) -> Any:
    """Convert a vector from eye view to up/down/nasal/temporal view.

    MATLAB equivalent: ``vis.vector2nasaltemporal``

    In the result the left half of the compass is temporal and the right half
    is nasal, for either eye.

    Args:
        v_in: Angle or array of angles, in compass degrees (0 is up, 90 is right).
        viewing_eye: ``'left'`` (or 0 or False) or ``'right'`` (or 1 or True).

    Returns:
        The angles in compass degrees, in [0, 360): ``v_in`` for the left eye,
        and its mirror image about the vertical for the right eye.

    Raises:
        ValueError: If ``viewing_eye`` is none of these.

    Example:
        >>> from vis.vector2nasaltemporal import vector2nasaltemporal
        >>> vector2nasaltemporal(90, "right")  # rightward is temporal for the right eye
        270.0
    """
    eye = viewing_eye.lower() if isinstance(viewing_eye, str) else viewing_eye
    if eye in ("left", 0):
        v_out = np.asarray(v_in, dtype=float)
    elif eye in ("right", 1):
        cartesian = np.deg2rad(90 - np.asarray(v_in, dtype=float))
        mirrored = np.arctan2(np.sin(cartesian), -np.cos(cartesian))
        v_out = 90 - np.rad2deg(mirrored)
    else:
        raise ValueError("viewing_eye must be 'left' (or 0) or 'right' (or 1).")
    # twice, because the first can give 360 for an input such as -1e-14
    v_out = np.mod(np.mod(v_out, 360), 360)
    return float(v_out) if np.ndim(v_out) == 0 else v_out
