"""Index values from a double Gaussian fit of a tuning curve.

MATLAB equivalent: ``+vis/+oridir/+index/oridir_fitindexes.m``
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vlt.neuro.vision.oridir.index.fit2fitdi import fit2fitdi
from vlt.neuro.vision.oridir.index.fit2fitdidiffsum import fit2fitdidiffsum
from vlt.neuro.vision.oridir.index.fit2fitoi import fit2fitoi
from vlt.neuro.vision.oridir.index.fit2fitoidiffsum import fit2fitoidiffsum

from ..fit import doublegaussian
from .angles import normalize_respstruct

__all__ = ["oridir_fitindexes"]


def _rectified(value: float) -> float:
    # fmin/fmax ignore NaN, as MATLAB's min and max do
    return float(np.fmin(np.fmax(value, 0), 1))


def oridir_fitindexes(respstruct: dict[str, Any]) -> dict[str, Any]:
    """Compute orientation/direction fits and index values.

    MATLAB equivalent: ``vis.oridir.index.oridir_fitindexes``. This is not
    ``vlt.neuro.vision.oridir.index.oridir_fitindexes``, which fits with
    ``otfit_carandini`` and does not normalize the angles.

    The fits may be garbage if the responses to different directions are not
    significantly different.

    Args:
        respstruct: ``curve``, whose rows are the directions tested (compass
            degrees), mean responses, standard deviations and standard errors;
            and optionally ``ind``, the trial responses for each direction. An
            orientation-only curve (see :func:`normalize_respstruct`) is
            doubled to go around the circle.

    Returns:
        A dict with

        - ``fit_parameters``: ``[Rsp, Rp, Ot, sigm, Rn]``
        - ``fit``: 2 rows, directions 0..359 and the fitted responses
        - ``ot_index``: (pref-orth)/pref
        - ``ot_index_diffsum``: (pref-orth)/(pref+orth)
        - ``dirpref``: Ot, the preferred direction, in [0, 360)
        - ``dir_index``: (pref-null)/pref
        - ``dir_index_diffsum``: (pref-null)/(pref+null)
        - ``tuning_width``: half width at half height, sigm*sqrt(log(4))

        and, for each of the four indexes, ``<name>_rectified``, limited to
        between 0 and 1.
    """
    respstruct, hasdirection = normalize_respstruct(respstruct)
    angles, responses = respstruct["curve"][0], respstruct["curve"][1]

    if not hasdirection:  # orientation only: the angles fit in a half circle; double them
        angles = np.mod(np.concatenate([angles, angles + 180]), 360)
        order = np.argsort(angles, kind="stable")
        angles = angles[order]
        responses = np.concatenate([responses, responses])[order]

    (Rsp, Rp, Rn, Ot, sigm), fit, _, _ = doublegaussian(angles, responses)  # noqa: N806

    fi: dict[str, Any] = {
        "fit_parameters": np.array([Rsp, Rp, Ot, sigm, Rn]),
        "fit": fit,
        "dirpref": float(Ot),
        "tuning_width": float(sigm * np.sqrt(np.log(4))),
    }
    for name, index in (
        ("ot_index", fit2fitoi),
        ("ot_index_diffsum", fit2fitoidiffsum),
        ("dir_index", fit2fitdi),
        ("dir_index_diffsum", fit2fitdidiffsum),
    ):
        fi[name] = index(fit)
        fi[f"{name}_rectified"] = _rectified(fi[name])
    return fi
