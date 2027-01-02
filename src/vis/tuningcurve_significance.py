"""Whether a cell responds, and whether its responses differ across stimuli.

MATLAB equivalent: ``+vis/tuningcurve_significance.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["tuningcurve_significance"]


def tuningcurve_significance(tuning_doc: Any) -> tuple[float, float]:
    """Two one-way ANOVAs of the responses of a tuning curve on single trials.

    MATLAB equivalent: ``vis.tuningcurve_significance``

    The responses are NOT control-subtracted, unlike those that are used for
    tuning curves and fits. Here the control stimulus is a group of its own.
    If it were also subtracted from the other groups, a cell that does not
    respond would differ from the control by its baseline activity.

    Complex responses (such as F1) are replaced by their magnitudes, and
    missing trials are left out.

    Args:
        tuning_doc: A 'stimulus_tuningcurve' document.

    Returns:
        ``(across_stimuli_p, visual_response_p)``: the P value across all
        stimuli, and the one across all stimuli and the control stimulus. They
        are the same if there are no responses to a control stimulus.
    """
    from vhlib.response_stats.neural_response_significance import neural_response_significance

    from vis.speed.curves import _by_stimulus

    curve = _by_stimulus(tuning_doc).document_properties["stimulus_tuningcurve"]

    def groups(name: str) -> list[np.ndarray]:
        found = []
        for real, imag in zip(curve[f"{name}_real"], curve[f"{name}_imaginary"], strict=True):
            trials = np.asarray(real, dtype=float) + 1j * np.asarray(imag, dtype=float)
            trials = trials[~np.isnan(trials)]
            found.append(np.abs(trials) if np.any(trials.imag != 0) else trials.real)
        return found

    resp: dict[str, Any] = {"ind": groups("individual_responses")}
    blank = groups("control_individual_responses")[0]
    if blank.size:
        resp["blankind"] = blank
    return neural_response_significance(resp)
