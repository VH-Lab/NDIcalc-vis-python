"""The frequency tuning calculators, in an NDI session and against MATLAB's results."""

# ruff: noqa: N806

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ndi.app.appdoc import DocExistsAction  # noqa: E402
from ndi.query import ndi_query  # noqa: E402

from ndi.calc.vis.frequency import (  # noqa: E402
    spatial_frequency_tuning,
    temporal_frequency_tuning,
)
from vis.frequency import dog  # noqa: E402

from .test_calc_contrast import (  # noqa: E402
    assert_stored_responses,
    mock_trials,
    run_self_test,
    stored_self_test,
    tuning_session,
)

SELF_TESTS = [
    (calculator, index)
    for calculator, n in ((spatial_frequency_tuning, 22), (temporal_frequency_tuning, 8))
    for index in range(1, n + 1)
]
#: The stored fitless values are from an older compute_halfwidth_interp, which
#: looked on a grid of 500 points from 0.01 to 60.
GRID_STEP = (60 - 0.01) / 499


@pytest.mark.parametrize("calculator", [spatial_frequency_tuning, temporal_frequency_tuning])
def test_frequency_tuning(calculator, tmp_path):
    label, x, trials = mock_trials(calculator, 8 if calculator is spatial_frequency_tuning else 6)
    trials = trials - 0.5  # below the control at some frequencies
    S, cell, tuning = tuning_session(tmp_path, label, x, trials, control=[1, 2, 3, 4, 5])
    calc = calculator(S)
    (made,) = calc.run(DocExistsAction.REPLACE)
    (doc,) = S.database_search(ndi_query("").isa(calc.document_type))
    assert doc.id == made.id == calc.run(DocExistsAction.NO_ACTION)[0].id
    assert doc.dependency_value("element_id") == cell.id
    assert doc.dependency_value("stimulus_tuningcurve_id") == tuning.id
    p = doc.document_properties
    assert p["app"]["name"] == calc.matlab_name
    ft = p[calc.result_type]
    np.testing.assert_allclose(np.transpose(ft["tuning_curve"]["individual"]), trials)
    assert ft["tuning_curve"]["control_mean_stddev"] == pytest.approx(
        np.std([1, 2, 3, 4, 5], ddof=1)
    )
    assert ft["fit_movshon_c"]["R2"] > ft["fit_movshon"]["R2"]
    assert ft["fit_movshon_c"]["Pref"] == pytest.approx(0.97, abs=0.1)
    # the absolute values are highest where there is no response
    assert ft["fitless"]["low_pass_index"] == 0
    assert ft["abs"]["fitless"]["low_pass_index"] == pytest.approx(1, abs=0.01)
    assert min(ft["fit_spline"]["fit"][:60]) < 0

    fig = plt.figure()
    h = calc.plot(doc, ax=fig.add_subplot(1, 2, 1))
    assert h["axes"].get_xlabel() == label.replace("_", " ").capitalize()
    assert h["axes"].get_xscale() == "log"
    np.testing.assert_array_equal(h["fit_dog"].get_ydata(), ft["fit_dog"]["fit"])
    h = calc.plot(doc, ax=fig.add_subplot(1, 2, 2), useAbsolute=True)
    np.testing.assert_array_equal(h["fit_dog"].get_ydata(), ft["abs"]["fit_dog"]["fit"])
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize(("calculator", "index"), SELF_TESTS)
def test_frequency_tuning_against_matlab(calculator, index, tmp_path):
    """Every result of MATLAB's self-tests, from the responses MATLAB used."""
    name = calculator.result_type
    expected = stored_self_test(calculator, index)[0][name]
    tc = expected["tuning_curve"]
    label, x, trials = mock_trials(calculator, index)
    np.testing.assert_allclose(tc[label], x)
    # the same cell; MATLAB's mock cells cannot fire at 0.1 spikes/s or less
    np.testing.assert_allclose(tc["mean"], trials.mean(axis=1), atol=0.11)

    S, *_ = tuning_session(tmp_path, label, x, np.transpose(tc["individual"]), rows_are_trials=True)
    (doc,) = calculator(S).run(DocExistsAction.REPLACE)
    ft = doc.document_properties[name]
    assert_stored_responses(ft["tuning_curve"], tc)
    for key, p in expected["significance"].items():
        assert ft["significance"][key] == pytest.approx(p, rel=1e-6, abs=1e-300)

    weights = 1 / (1 + np.array(tc["stddev"]))
    highest = max(tc["mean"])

    def dog_error(fit):
        return np.sum(weights * (dog(x, fit["parameters"][-4:]) - tc["mean"]) ** 2)

    for found, stored in ((ft, expected), (ft["abs"], expected["abs"])):
        fitless, e = found["fitless"], stored["fitless"]
        for key in ("L50", "Pref", "H50"):
            value = np.array(e[key], dtype=float)
            np.testing.assert_allclose(fitless[key], value, atol=GRID_STEP, err_msg=key)
        assert np.isinf(fitless["bandwidth"]) == np.isnan(fitless["L50"])
        for key in ("low_pass_index", "high_pass_index"):
            assert fitless[key] == pytest.approx(e[key])
        for key in ("fit_dog", "fit_movshon", "fit_movshon_c", "fit_spline", "fit_gausslog"):
            fit, e = found[key], stored[key]
            assert fit.keys() == e.keys()
            assert np.shape(fit.get("parameters")) == np.shape(e.get("parameters"))
            np.testing.assert_allclose(fit["values"], e["values"])
            np.testing.assert_allclose(fit["fit"], e["fit"], atol=3e-3 * highest, err_msg=key)
            # never a worse fit than MATLAB's
            if key == "fit_dog":
                assert dog_error(fit) <= dog_error(e) * (1 + 1e-6)
            elif key != "fit_spline":
                assert 1 - fit["R2"] <= (1 - e["R2"]) * (1 + 1e-6)
            assert fit["R2"] == pytest.approx(e["R2"], abs=1e-4)
            for point in ("L50", "H50", "Pref", "bandwidth"):
                # the Pref of fit_gausslog is a response, and the others frequencies
                atol = 1e-3 * highest if (key, point) == ("fit_gausslog", "Pref") else 1e-9
                value = np.array(e[point], dtype=float)
                np.testing.assert_allclose(
                    fit[point], value, rtol=1e-6, atol=atol, err_msg=f"{key} {point}"
                )


@pytest.mark.parametrize(("calculator", "index"), SELF_TESTS)
def test_frequency_tuning_self_test(calculator, index, tmp_path):
    run_self_test(calculator, index, tmp_path)
