"""The orientation / direction tuning calculator, in an NDI session and against MATLAB's results."""

# ruff: noqa: N803, N806

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ndi.app.appdoc import DocExistsAction  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.query import ndi_query  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.subject import ndi_subject  # noqa: E402

from ndi.calc.vis.oridir import oridir_tuning  # noqa: E402
from vis.oridir import doublegaussianfunc  # noqa: E402

MOCKS = (
    Path(os.environ.get("NDICALC_VIS_MATLAB_PATH", "")) / "+ndi/+calc/+vis/mock/oridir_tuning"
    if os.environ.get("NDICALC_VIS_MATLAB_PATH")
    else None
)
DIRECTIONS = np.arange(0.0, 360, 30)


@pytest.fixture
def make_session(tmp_path):
    """A function that makes a session with the tuning curve of a cell.

    TRIALS and CONTROL are the responses, one row per direction.
    """

    def make(directions, trials, control, label="angle"):
        S = ndi_session_dir("mock", tmp_path)
        subject = ndi_subject("mock@nosuchlab.org", "").newdocument()
        S.database_add(subject)
        cell = ndi_element_timeseries(
            session=S,
            name="cell",
            reference=1,
            type="spikes",
            underlying_element=None,
            direct=False,
            subject_id=subject.id,
        )
        S.database_add(cell.newdocument())

        def add(doc_type, dependencies, **properties):
            doc = S.newdocument(doc_type, **properties)
            for name, value in dependencies.items():
                doc.set_dependency_value(name, value)
            S.database_add(doc)
            return doc

        scalar = add(
            "stimulus/stimulus_response_scalar",
            {
                "element_id": cell.id,
                "stimulator_id": cell.id,
                "stimulus_presentation_id": cell.id,
                "stimulus_control_id": cell.id,
                "stimulus_response_scalar_parameters_id": cell.id,
            },
            **{
                "stimulus_response.element_epochid": "epoch1",
                "stimulus_response.stimulator_epochid": "epoch1",
                "stimulus_response_scalar.response_type": "mean",
            },
        )
        trials, control = np.asarray(trials), np.asarray(control)
        n, reps = trials.shape
        curve = {
            "independent_variable_label": [label],
            "independent_variable_value": list(directions),
            "stimid": [[k + 1] for k in range(n)],
            "response_mean": trials.real.mean(axis=1).tolist(),
            "response_stddev": [0] * n,
            "response_stderr": [0] * n,
            "individual_responses_real": trials.real.tolist(),
            "individual_responses_imaginary": trials.imag.tolist(),
            "stimulus_presentation_number": [[k + 1] * reps for k in range(n)],
            "control_stimid": [[n + 1]] * n,
            "control_response_mean": [0] * n,
            "control_response_stddev": [0] * n,
            "control_response_stderr": [0] * n,
            "control_individual_responses_real": control.real.tolist(),
            "control_individual_responses_imaginary": control.imag.tolist(),
            "response_units": "spikes/s",
        }
        tuning = add(
            "stimulus/stimulus_tuningcurve",
            {"element_id": cell.id, "stimulus_response_scalar_id": scalar.id},
            **{f"stimulus_tuningcurve.{k}": v for k, v in curve.items()},
        )
        return S, cell, tuning

    return make


def _mock_trials(index, noise=0.5, reps=5):
    """Trials of mock cell number INDEX, with a response of 2, 4, ... to the control."""
    r = oridir_tuning(None).generate_mock_parameters("highSNR", index)[3][:-1]
    trials = r[:, None] + noise * np.random.default_rng(0).normal(size=(r.size, reps))
    control = np.tile(2.0 * np.arange(1, reps + 1), (r.size, 1))
    return trials, control


def test_oridir_tuning(make_session):
    trials, control = _mock_trials(1)
    S, cell, tuning = make_session(DIRECTIONS, trials + control, control)
    calc = oridir_tuning(S)
    (made,) = calc.run(DocExistsAction.REPLACE)
    # it is in the database, and running again does not make another
    (doc,) = S.database_search(ndi_query("").isa("oridirtuning_calc"))
    assert doc.id == made.id == calc.run(DocExistsAction.NO_ACTION)[0].id
    assert doc.dependency_value("element_id") == cell.id
    assert doc.dependency_value("stimulus_tuningcurve_id") == tuning.id
    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.oridir_tuning"

    ot = p["orientation_direction_tuning"]
    assert ot["properties"] == {
        "coordinates": "compass",
        "response_units": "spikes/s",
        "response_type": "mean",
    }
    # the control is subtracted trial by trial, and the standard deviation divides by n-1
    curve = ot["tuning_curve"]
    np.testing.assert_allclose(np.transpose(curve["individual"]), trials)
    np.testing.assert_allclose(np.transpose(curve["raw_individual"]), trials + control)
    np.testing.assert_allclose(np.transpose(curve["control_individual"]), control)
    np.testing.assert_allclose(curve["stddev"], trials.std(axis=1, ddof=1))
    np.testing.assert_allclose(curve["stderr"], trials.std(axis=1, ddof=1) / np.sqrt(5))

    assert ot["significance"]["across_stimuli_anova_p"] < 1e-6
    assert ot["vector"]["orientation_preference"] == pytest.approx(45, abs=2)
    assert ot["vector"]["direction_preference"] == pytest.approx(45, abs=5)
    assert ot["vector"]["half_low"] < 45 < ot["vector"]["half_high"]
    fit = ot["fit"]
    np.testing.assert_allclose(fit["double_gaussian_parameters"], [0, 20, 45, 30, 10], atol=2)
    assert fit["double_gaussian_fit_angles"] == list(range(360))
    assert fit["orientation_angle_preference"] == pytest.approx(
        fit["direction_angle_preference"] % 180
    )
    assert fit["hwhh"] == pytest.approx(30 * np.sqrt(2 * np.log(2)), abs=3)

    h = calc.plot(doc, ax=plt.figure().add_subplot(), plot_tuning_curve_log=True)
    ax = h["axes"]
    assert ax.get_title().startswith(f"{cell.elementstring()}.spikes; mean\n")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Direction (°)", "spikes/s")
    np.testing.assert_allclose(h["fitline"].get_ydata(), fit["double_gaussian_fit_values"])
    ax.figure.canvas.draw()
    h = calc.plot(
        doc,
        ax=plt.figure().add_subplot(),
        suppress_x_label=True,
        suppress_y_label=True,
        suppress_title=True,
    )
    assert (h["axes"].get_title(), h["axes"].get_xlabel(), h["axes"].get_ylabel()) == ("",) * 3
    plt.close("all")


def test_complex_responses_become_magnitudes(make_session):
    """Responses at the temporal frequency: subtract as vectors, then take the size."""
    trials, _ = _mock_trials(1, noise=0.2)
    control = np.full(trials.shape, 1 + 1j)
    S, *_ = make_session(DIRECTIONS, trials * np.exp(0.7j) + control, control)
    (doc,) = oridir_tuning(S).run(DocExistsAction.REPLACE)
    curve = doc.document_properties["orientation_direction_tuning"]["tuning_curve"]
    np.testing.assert_allclose(np.transpose(curve["individual"]), np.abs(trials))
    np.testing.assert_allclose(curve["mean"], np.abs(trials.mean(axis=1)))
    np.testing.assert_allclose(curve["stddev"], trials.std(axis=1, ddof=1))
    np.testing.assert_allclose(curve["control_individual"], np.sqrt(2))


def test_missing_trials(make_session):
    trials, control = _mock_trials(1)
    trials[2, 4] = np.nan
    S, *_ = make_session(DIRECTIONS, trials, 0 * control)
    (doc,) = oridir_tuning(S).run(DocExistsAction.REPLACE)
    ot = doc.document_properties["orientation_direction_tuning"]
    assert ot["tuning_curve"]["mean"][2] == pytest.approx(trials[2, :4].mean())
    assert ot["tuning_curve"]["stderr"][2] == pytest.approx(trials[2, :4].std(ddof=1) / 2)
    assert ot["vector"]["direction_preference"] == pytest.approx(45, abs=5)


def test_a_nan_response_makes_no_document(make_session):
    trials, control = _mock_trials(1)
    trials[3] = np.nan
    S, *_ = make_session(DIRECTIONS, trials, control)
    with pytest.warns(UserWarning, match="NaN"):
        assert oridir_tuning(S).run(DocExistsAction.REPLACE) == []
    assert S.database_search(ndi_query("").isa("oridirtuning_calc")) == []


@pytest.mark.parametrize(
    ("label", "found"), [("Orientation", 1), ("Direction", 1), ("angle", 1), ("contrast", 0)]
)
def test_inputs(make_session, label, found):
    trials, control = _mock_trials(1)
    S, *_ = make_session(DIRECTIONS, trials, control, label=label)
    calc = oridir_tuning(S)
    parameters = calc.default_search_for_input_parameters()
    assert len(calc.search_for_input_parameters(parameters)) == found
    with pytest.raises(ValueError, match="Could not find"):
        calc.calculate({"input_parameters": {}, "depends_on": []})


def test_mock_parameters():
    calc = oridir_tuning(None)
    assert calc.numberOfSelfTests == 7
    parameters, variable, x, r = calc.generate_mock_parameters("highSNR", 4)
    assert (parameters, variable) == ({"sFrequency": 0.5, "tFrequency": 2}, ["angle"])
    np.testing.assert_array_equal(x, [*DIRECTIONS, np.nan])
    np.testing.assert_allclose(r, [*doublegaussianfunc(DIRECTIONS, [10, 20, 10, 45, 30]), 0])
    np.testing.assert_array_equal(calc.generate_mock_parameters("lowSNR", 11)[3], r)


@pytest.mark.parametrize("index", range(1, 8))
def test_oridir_tuning_against_matlab(make_session, index):
    """MATLAB's self-tests, from the responses MATLAB analyzed, with MATLAB's tolerances."""
    if MOCKS is None:
        pytest.skip("NDICALC_VIS_MATLAB_PATH is not set")
    expected = json.loads((MOCKS / f"mock.{index}.json").read_text())
    comparison = json.loads((MOCKS / f"mock.{index}.compare.json").read_text())
    curve = expected["orientation_direction_tuning"]["tuning_curve"]
    # the same stimuli and nearly the same responses as the mock cell here
    _, _, x, r = oridir_tuning(None).generate_mock_parameters("highSNR", index)
    np.testing.assert_allclose(curve["direction"], x[:-1])
    np.testing.assert_allclose(curve["mean"], r[:-1], atol=1)

    S, *_ = make_session(
        curve["direction"],
        np.transpose(curve["raw_individual"]),
        np.transpose(curve["control_individual"]),
    )
    (doc,) = oridir_tuning(S).run(DocExistsAction.REPLACE)
    checked = 0
    for item in comparison["comparisonStruct"]:
        name, tolerance = item["name"], item["toleranceAmount"]
        if item["comparisonMethod"] == "none":
            continue
        found, wanted = doc.document_properties, expected
        for part in name.split("."):
            found, wanted = found[part], wanted[part]
        found, wanted = np.asarray(found, dtype=float), np.asarray(wanted, dtype=float)
        if item["comparisonMethod"] == "pValueConsistent":
            np.testing.assert_array_equal(found < tolerance, wanted < tolerance, err_msg=name)
        else:
            assert item["comparisonMethod"] == "abs difference"
            assert found.shape == wanted.shape, name
            assert np.all(np.abs(found - wanted) <= tolerance), name
        checked += 1
    assert checked == 23

    # everything that is not a fit is the same to rounding
    ot, wanted = doc.document_properties["orientation_direction_tuning"], None
    wanted = expected["orientation_direction_tuning"]
    for part in ("tuning_curve", "significance", "vector"):
        for name, value in wanted[part].items():
            np.testing.assert_allclose(
                ot[part][name], value, rtol=1e-6, atol=1e-9, err_msg=f"{part}.{name}"
            )
