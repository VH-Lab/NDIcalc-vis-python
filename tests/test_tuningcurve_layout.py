"""The individual responses of a tuning curve, as MATLAB and as NDI-python write them."""

import numpy as np
import pytest
from ndi.document import ndi_document

from vis.speed.curves import _by_stimulus

PARTS = ("individual_responses_real", "individual_responses_imaginary")


def _document(trials, by_repetition):
    """A document of TRIALS, one row per stimulus, in one of the two layouts."""
    control = np.full(trials.shape, 2 + 1j)
    curve = {"response_mean": np.abs(np.nanmean(trials, axis=1)).tolist()}
    for kind, values in (("", trials), ("control_", control)):
        for name, part in zip(PARTS, (values.real, values.imag), strict=True):
            curve[kind + name] = np.squeeze(part.T if by_repetition else part).tolist()
    return ndi_document({"stimulus_tuningcurve": curve})


@pytest.mark.parametrize("by_repetition", [True, False])
@pytest.mark.parametrize("repetitions", [1, 5, 6, 8])
def test_one_row_per_stimulus(by_repetition, repetitions):
    rng = np.random.default_rng(3)
    trials = rng.normal(size=(6, repetitions)) + 10 * np.arange(6)[:, None]
    trials = trials + 1j * rng.normal(size=trials.shape)
    if repetitions > 1:
        trials[2, -1] = np.nan
    document = _document(trials, by_repetition)
    before = str(document.document_properties)

    curve = _by_stimulus(document).document_properties["stimulus_tuningcurve"]

    np.testing.assert_allclose(curve[PARTS[0]], trials.real)
    np.testing.assert_allclose(curve[PARTS[1]], trials.imag)
    assert np.shape(curve["control_" + PARTS[0]]) == trials.shape
    assert str(document.document_properties) == before


def test_one_stimulus():
    document = _document(np.array([[1.0, 2.0, 3.0]]), by_repetition=True)
    curve = _by_stimulus(document).document_properties["stimulus_tuningcurve"]
    assert curve[PARTS[0]] == [[1.0, 2.0, 3.0]]
