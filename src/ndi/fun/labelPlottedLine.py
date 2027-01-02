"""Name a plotted line.

MATLAB equivalent: ``+ndi/+fun/labelPlottedLine.m``
"""

from __future__ import annotations

from typing import Any

__all__ = ["labelPlottedLine"]


def labelPlottedLine(h: Any, name: str) -> Any:  # noqa: N802
    """Name a plotted line, so that a legend can tell which one it is.

    MATLAB equivalent: ndi.fun.labelPlottedLine

    It never raises an error, so a plot does not fail because something in it
    cannot be named.

    Args:
        h: The matplotlib line, or any other artist.
        name: The name.

    Returns:
        ``h``.

    Example:
        >>> (h,) = ax.plot(x, y, "b-")
        >>> labelPlottedLine(h, "Movshon et al. 2005 fit")
        >>> ax.legend()
    """
    try:
        h.set_label(name)
    except Exception:  # noqa: BLE001
        pass
    return h
