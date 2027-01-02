"""Demonstrations of the responses and fits of speed tuning curves.

MATLAB equivalents: ``+vis/+speed/+test/`` fittest.m, responseplay.m
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import fit, plottuning, tuningfunc

__all__ = ["fittest", "responseplay"]

FREQUENCIES = [0.05, 0.08, 0.1, 0.2, 0.4, 0.8, 1.2], [0.5, 1, 2, 4, 8, 16, 32]


def fittest() -> dict[str, Any]:
    """Make responses from a model of speed tuning, and find its parameters with a fit.

    MATLAB equivalent: vis.speed.test.fittest

    Plots the responses and the fit, each in a new figure, and prints the
    parameters of the model above those of the fit. They should match.

    Returns:
        A dict with ``SF``, ``TF``, the parameters ``P`` and responses ``R`` of
        the model, those of the fit, ``P_`` and ``R_``, and the two
        ``figures``.
    """
    import matplotlib.pyplot as plt

    SF, TF = np.meshgrid(*FREQUENCIES)  # noqa: N806
    P = np.array([50, 0, 0.2, 0.1, 1, 0.2, 2])  # noqa: N806
    R = tuningfunc(SF, TF, P)  # noqa: N806
    original = plt.figure()
    plottuning(SF, TF, R)
    plt.title("Original")

    P_ = fit(SF, TF, R)[0]  # noqa: N806
    R_ = tuningfunc(SF, TF, P_)  # noqa: N806
    fitted = plt.figure()
    plottuning(SF, TF, R_, linestyle="-")
    plt.title("Fit")
    print(np.array2string(np.vstack([P, P_]), precision=4, suppress_small=True))
    return {
        "SF": SF,
        "TF": TF,
        "P": P,
        "R": R,
        "P_": P_,
        "R_": R_,
        "figures": [original, fitted],
    }


def responseplay() -> dict[str, Any]:
    """Plot the temporal frequency tuning of a cell with no speed tuning.

    MATLAB equivalent: vis.speed.test.responseplay

    The plot, in a new figure, is at the preferred spatial frequency. The
    frequencies and responses are also printed.

    Returns:
        A dict with ``SF``, ``TF``, ``R``, and the parameters of the model:
        ``A``, ``zeta``, ``xi``, ``sigma_sf``, ``sigma_tf``, ``sf0`` and
        ``tf0``.
    """
    import matplotlib.pyplot as plt

    SF, TF = np.meshgrid(*FREQUENCIES)  # noqa: N806
    parameters = {
        "A": 1,
        "zeta": 0,
        "xi": 0,
        "sigma_sf": 0.2,
        "sigma_tf": 4,
        "sf0": 0.1,
        "tf0": 4,
    }
    R = tuningfunc(SF, TF, list(parameters.values()))  # noqa: N806
    for name, values in (("SF", SF), ("TF", TF), ("R", R)):
        print(f"{name} =\n{np.array2string(values, precision=4, suppress_small=True)}")
    ax = plt.figure().add_subplot()
    ax.plot(TF[:, 2], R[:, 2], "o", fillstyle="none")
    ax.set_xlabel("Temporal frequency (Hz)", fontstyle="italic")
    ax.set_ylabel("Response", fontstyle="italic")
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontstyle("italic")
    return {"SF": SF, "TF": TF, **parameters, "R": R}
