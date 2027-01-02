"""The ANOVAs of the tuning calculators compare raw responses with the raw control."""

import numpy as np
import pytest
from ndi.document import ndi_document
from scipy.stats import f_oneway

from ndi.calc.vis import (
    contrast_tuning,
    oridir_tuning,
    spatial_frequency_tuning,
    temporal_frequency_tuning,
)
from vis.speed import extract_tuning_curve
from vis.tuningcurve_significance import tuningcurve_significance

from .test_calc_contrast import tuning_session

NOISE = 0.5 * np.random.default_rng(1).normal(size=(9, 5))
OCTAVES = 0.05 * 2.0 ** np.arange(8)
CASES = [
    (oridir_tuning, "calculate_oridir_indexes", "angle", np.arange(8) * 45.0),
    (contrast_tuning, "calculate_contrast_indexes", "contrast", np.arange(1, 9) / 8),
    (spatial_frequency_tuning, None, "spatial_frequency", OCTAVES),
    (temporal_frequency_tuning, None, "temporal_frequency", OCTAVES),
    (None, None, "speed", np.array([[s, t] for s in (0.05, 0.1) for t in (1, 2, 4, 8)])),
]


@pytest.mark.parametrize("calculator, method, label, x", CASES, ids=[c[2] for c in CASES])
@pytest.mark.parametrize("control_level", [20, 10])
def test_raw_responses_are_compared_with_the_raw_control(
    tmp_path, calculator, method, label, x, control_level
):
    """20 spikes/s to all stimuli: no response if the control is 20, a response if it is 10."""
    responses, control = 20 + NOISE[:8], control_level + NOISE[8]
    S, _, tuning = tuning_session(tmp_path, label, x, responses - control, control)  # noqa: N806
    if calculator is None:
        result = extract_tuning_curve(S, tuning)
    else:
        calculate = getattr(calculator(S), method or f"calculate_{label}_indexes")
        (result,) = (
            v
            for v in calculate(tuning).document_properties.values()
            if isinstance(v, dict) and "significance" in v
        )

    p = result["significance"]
    assert p["across_stimuli_anova_p"] == pytest.approx(f_oneway(*responses).pvalue)
    visual = p["visual_response_anova_p"]
    assert visual == pytest.approx(f_oneway(*responses, control).pvalue)
    assert visual > 0.05 if control_level == 20 else visual < 1e-6
    # the tuning curve, which the fits use, still has the control subtracted
    curve = result["tuning_curve"]
    np.testing.assert_allclose(np.ravel(curve["mean"]), (responses - control).mean(axis=1))
    np.testing.assert_allclose(np.transpose(curve["individual"]), responses - control)


def _document(responses, control):
    control = np.tile(control, (len(responses), 1))
    curve = {"response_mean": np.abs(np.nanmean(responses, axis=1)).tolist()}
    for name, values in (("", responses), ("control_", control)):
        curve[f"{name}individual_responses_real"] = values.real.tolist()
        curve[f"{name}individual_responses_imaginary"] = values.imag.tolist()
    return ndi_document({"stimulus_tuningcurve": curve})


def test_complex_responses_and_missing_trials():
    responses = (5 + NOISE[:8]) * np.exp(0.7j)
    responses[2, 4] = np.nan
    groups = [np.abs(r[~np.isnan(r)]) for r in responses]
    across, visual = tuningcurve_significance(_document(responses, (5 + NOISE[8]) * np.exp(-2j)))
    assert across == pytest.approx(f_oneway(*groups).pvalue)
    assert visual == pytest.approx(f_oneway(*groups, 5 + NOISE[8]).pvalue)


def test_no_control_stimulus():
    across, visual = tuningcurve_significance(_document(NOISE[:8], np.full(5, np.nan)))
    assert across == visual == pytest.approx(f_oneway(*NOISE[:8]).pvalue)
