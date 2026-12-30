"""Putting the stimulus angles of a tuning curve in a standard form.

MATLAB equivalents: ``+vis/+oridir/+index/`` angular_span.m,
normalize_respstruct.m
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["angular_span", "normalize_respstruct"]


def angular_span(angles: Any) -> float:
    """The smallest arc of the circle that holds a set of angles, in degrees.

    MATLAB equivalent: ``vis.oridir.index.angular_span``

    It is 360 minus the largest gap between neighbouring angles once they are
    wrapped to [0, 360), counting the gap from the last angle back to the
    first. It does not depend on where the set starts: [0, 45, 90, 135] and
    [270, 315, 0, 45] both span 135 degrees.

    A set of stimulus angles spans less than 180 degrees only if it samples
    orientation alone; one that spans 180 degrees or more samples direction.
    An empty set spans 0.
    """
    a = np.sort(np.mod(np.asarray(angles, dtype=float).ravel(), 360))
    if a.size == 0:
        return 0.0
    return float(360 - np.max(np.diff(np.append(a, a[0] + 360))))


def normalize_respstruct(respstruct: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Put a tuning curve's angles in [0, 360) and in order.

    MATLAB equivalent: ``vis.oridir.index.normalize_respstruct``

    Args:
        respstruct: ``curve``, whose rows are angles (compass degrees), mean
            responses, standard deviations and standard errors; and, if
            present, ``ind``, a list of the trial responses for each angle.

    Returns:
        ``(respstruct, hasdirection)``. The first is a copy with the angles
        wrapped to [0, 360) and the columns of ``curve`` and the entries of
        ``ind`` sorted by angle, so that each angle keeps its own responses.
        ``hasdirection`` is True if the angles span 180 degrees or more (see
        :func:`angular_span`), so that the curve samples direction.

    Raises:
        ValueError: If two angles are the same after wrapping, such as 0 and 360.
    """
    curve = np.array(respstruct["curve"], dtype=float)
    angles = np.mod(curve[0], 360)
    order = np.argsort(angles, kind="stable")
    angles = angles[order]
    if np.unique(angles).size < angles.size:
        raise ValueError(
            "Two stimulus angles are the same after wrapping to [0, 360): " f"{angles.tolist()}."
        )
    curve = curve[:, order]
    curve[0] = angles
    normalized = {**respstruct, "curve": curve}
    if "ind" in respstruct:
        normalized["ind"] = [respstruct["ind"][i] for i in order]
    return normalized, angular_span(angles) >= 180
