"""The contrast calculators, in an NDI session and against MATLAB's results."""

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

from ndi.calc.vis.contrast import contrast_sensitivity, contrast_tuning  # noqa: E402
from vis.contrast import naka_rushton_func  # noqa: E402


def stored_self_test(calculator, index):
    """The result of MATLAB's self-test, and its tolerances as {field: (method, amount)}."""
    path = os.environ.get("NDICALC_VIS_MATLAB_PATH")
    if not path:
        pytest.skip("NDICALC_VIS_MATLAB_PATH is not set")
    folder = Path(path) / "+ndi/+calc/+vis/mock" / calculator.__name__
    expected = json.loads((folder / f"mock.{index}.json").read_text())
    compare = json.loads((folder / f"mock.{index}.compare.json").read_text())
    tolerances = {
        c["name"]: (c["comparisonMethod"], c["toleranceAmount"])
        for c in compare["comparisonStruct"]
        if c["comparisonMethod"] != "none"
    }
    return expected, tolerances


def assert_within_tolerances(actual, expected, tolerances):
    """The comparison of MATLAB's self-tests (ndi.database.doctools.docComparison)."""
    assert tolerances
    for field, (method, amount) in tolerances.items():
        a, e = actual, expected
        for name in field.split("."):
            a, e = a[name], e[name]
        a, e = np.array(a, dtype=float), np.array(e, dtype=float)
        assert a.shape == e.shape, field
        if method == "abs difference":
            assert np.all(np.abs(a - e) <= amount), field
        elif method == "abs percent difference":
            assert np.all(np.abs(a - e) <= amount / 100 * np.abs(e)), field
        else:
            assert method == "pValueConsistent"
            assert np.all((a < amount) == (e < amount)), field


def tuning_session(path, label, x, trials, control=(0.0,) * 5, rows_are_trials=False):
    """A session with one cell and its tuning curve; TRIALS has one row per stimulus."""
    S = ndi_session_dir("mock", path)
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

    names = ("element_id", "stimulator_id", "stimulus_presentation_id", "stimulus_control_id")
    scalar = add(
        "stimulus/stimulus_response_scalar",
        dict.fromkeys((*names, "stimulus_response_scalar_parameters_id"), cell.id),
        **{"stimulus_response_scalar.response_type": "mean"},
    )
    trials = np.asarray(trials, dtype=float)
    n = len(trials)
    controls = np.tile(np.asarray(control, dtype=float), (n, 1))
    rows = {
        "individual_responses_real": trials + controls,
        "individual_responses_imaginary": 0 * trials,
        "control_individual_responses_real": controls,
        "control_individual_responses_imaginary": 0 * controls,
    }
    zeros = [0.0] * n
    curve = {
        "independent_variable_label": [label],
        "independent_variable_value": np.asarray(x).tolist(),
        "stimid": [[k + 1] for k in range(n)],
        "response_mean": trials.mean(axis=1).tolist(),
        "response_stddev": zeros,
        "response_stderr": zeros,
        "stimulus_presentation_number": [[k + 1] * trials.shape[1] for k in range(n)],
        "control_stimid": [[n + 1]] * n,
        "control_response_mean": zeros,
        "control_response_stddev": zeros,
        "control_response_stderr": zeros,
        "response_units": "spikes/s",
        **{k: (v.T if rows_are_trials else v).tolist() for k, v in rows.items()},
    }
    tuning = add(
        "stimulus/stimulus_tuningcurve",
        {"element_id": cell.id, "stimulus_response_scalar_id": scalar.id},
        **{f"stimulus_tuningcurve.{k}": v for k, v in curve.items()},
    )
    return S, cell, tuning


def mock_trials(calculator, index, seed=0):
    """The stimuli and 5 responses to each, with the noise of MATLAB's 'highSNR'.

    A rate below 0 gives no spikes.
    """
    _, (label,), x, r = calculator(None).generate_mock_parameters("highSNR", index)
    r = np.maximum(r[:-1, None], 0)
    return label, x[:-1], r * (1 + 0.001 * np.random.default_rng(seed).normal(size=(x.size - 1, 5)))


def run_self_test(calculator, index, path):
    """Run CALCULATOR on fresh mock responses, and compare as MATLAB's self-test does."""
    expected, tolerances = stored_self_test(calculator, index)
    S, *_ = tuning_session(path, *mock_trials(calculator, index, seed=index))
    (doc,) = calculator(S).run(DocExistsAction.REPLACE)
    assert_within_tolerances(doc.document_properties, expected, tolerances)


def assert_stored_responses(tc, expected):
    """The tuning curve fields that are calculated from single trials."""
    for name in ("mean", "stddev", "stderr", "individual"):
        np.testing.assert_allclose(tc[name], expected[name], rtol=1e-9, atol=1e-12, err_msg=name)


def test_contrast_tuning(tmp_path):
    label, x, trials = mock_trials(contrast_tuning, 2)
    S, cell, tuning = tuning_session(tmp_path, label, x, trials, control=[1, 2, 3, 4, 5])
    calc = contrast_tuning(S)
    (made,) = calc.run(DocExistsAction.REPLACE)
    (doc,) = S.database_search(ndi_query("").isa("contrasttuning_calc"))
    assert doc.id == made.id == calc.run(DocExistsAction.NO_ACTION)[0].id
    assert doc.dependency_value("element_id") == cell.id
    assert doc.dependency_value("stimulus_tuningcurve_id") == tuning.id
    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.contrast_tuning"
    assert p["contrasttuning_calc"]["input_parameters"] == {}
    ct = p["contrast_tuning"]
    assert ct["properties"] == {"response_units": "spikes/s", "response_type": "mean"}
    # the control is subtracted trial by trial, and its spread divides by n-1
    np.testing.assert_allclose(np.transpose(ct["tuning_curve"]["individual"]), trials)
    assert ct["tuning_curve"]["control_stddev"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    np.testing.assert_allclose(
        ct["fit"]["naka_rushton_RBNS_parameters"], calc.mock_cells[1], rtol=0.02
    )
    assert ct["fit"]["naka_rushton_RBNS_saturation_index"] > 0.1
    assert ct["fit"]["naka_rushton_RBNS_pref"] < 1

    h = calc.plot(doc, ax=plt.figure().add_subplot())
    assert h["axes"].get_title() == cell.elementstring()
    assert h["axes"].get_ylabel() == "Response (mean, spikes/s)"
    np.testing.assert_allclose(h["RBNS"].get_xdata(), np.arange(101) / 100)
    h["axes"].figure.canvas.draw()
    plt.close("all")


def test_contrast_tuning_of_a_cell_with_no_positive_response(tmp_path):
    x = np.logspace(-1, 0, 10)
    trials = -np.linspace(1, 2, 10)[:, None] + np.random.default_rng(0).normal(0, 0.1, (10, 5))
    S, *_ = tuning_session(tmp_path, "Contrast", x, trials)
    (doc,) = contrast_tuning(S).run(DocExistsAction.REPLACE)
    (doc,) = S.database_search(ndi_query("base.id") == doc.id)
    ct = doc.document_properties["contrast_tuning"]
    assert ct["fitless"]["interpolated_c50"] == []
    assert ct["fit"]["naka_rushton_RB_sensitivity"] == [0] * 10


def test_contrast_tuning_needs_its_input(tmp_path):
    S, *_ = tuning_session(tmp_path, *mock_trials(contrast_tuning, 1))
    with pytest.raises(ValueError, match="Could not find"):
        contrast_tuning(S).calculate({"input_parameters": {}, "depends_on": []})


def test_missing_trials(tmp_path):
    label, x, trials = mock_trials(contrast_tuning, 1)
    trials[3, 4] = np.nan
    S, *_ = tuning_session(tmp_path, label, x, trials, rows_are_trials=True)
    (doc,) = contrast_tuning(S).run(DocExistsAction.REPLACE)
    ct = doc.document_properties["contrast_tuning"]
    assert ct["tuning_curve"]["mean"][3] == pytest.approx(np.mean(trials[3, :4]))
    assert 0 <= ct["significance"]["visual_response_anova_p"] < 1e-50


@pytest.mark.parametrize("index", range(1, 10))
def test_contrast_tuning_against_matlab(index, tmp_path):
    """Every result of MATLAB's self-tests, from the responses MATLAB used."""
    expected = stored_self_test(contrast_tuning, index)[0]["contrast_tuning"]
    tc = expected["tuning_curve"]
    _, x, _ = mock_trials(contrast_tuning, index)
    np.testing.assert_allclose(tc["contrast"], x)  # the same cell
    rmax, *P = contrast_tuning.mock_cells[index - 1]
    np.testing.assert_allclose(tc["mean"], rmax * naka_rushton_func(x, *P), rtol=2e-3)

    S, *_ = tuning_session(
        tmp_path, "contrast", x, np.transpose(tc["individual"]), rows_are_trials=True
    )
    (doc,) = contrast_tuning(S).run(DocExistsAction.REPLACE)
    ct = doc.document_properties["contrast_tuning"]
    assert_stored_responses(ct["tuning_curve"], tc)
    for name, p in expected["significance"].items():
        assert ct["significance"][name] == pytest.approx(p, rel=1e-6, abs=1e-300)
    assert ct["fitless"]["interpolated_c50"] == pytest.approx(
        expected["fitless"]["interpolated_c50"]
    )

    def sse(parameters):
        rm, *rest = parameters
        return np.sum((rm * naka_rushton_func(x, *rest) - tc["mean"]) ** 2)

    for name in ("RB", "RBN", "RBNS"):
        prefix = f"naka_rushton_{name}_"
        f = {k.removeprefix(prefix): v for k, v in ct["fit"].items() if k.startswith(prefix)}
        e = {k.removeprefix(prefix): v for k, v in expected["fit"].items() if k.startswith(prefix)}
        assert f.keys() == e.keys()
        assert sse(f["parameters"]) <= sse(e["parameters"]) * (1 + 1e-6)
        np.testing.assert_allclose(f["values"], e["values"], atol=1e-3 * max(e["values"]))
        np.testing.assert_allclose(f["parameters"], e["parameters"], rtol=5e-3)
        assert f["pref"] == pytest.approx(e["pref"])
        assert f["empirical_c50"] == pytest.approx(e["empirical_c50"])
        assert f["r2"] == pytest.approx(e["r2"], abs=1e-6)
        assert f["relative_max_gain"] == pytest.approx(e["relative_max_gain"], rel=5e-3)
        assert f["saturation_index"] == pytest.approx(e["saturation_index"], abs=1e-6)
        # one step of the contrasts at which the fit is examined
        with np.errstate(divide="ignore"):
            steps = np.abs(1 / np.array(f["sensitivity"]) - 1 / np.array(e["sensitivity"], float))
        assert np.all(steps[np.isfinite(steps)] <= 1.01e-4)


@pytest.mark.parametrize("index", range(1, 10))
def test_contrast_tuning_self_test(index, tmp_path):
    run_self_test(contrast_tuning, index, tmp_path)


def test_contrast_sensitivity(tmp_path):
    S = ndi_session_dir("mock", tmp_path)
    calc = contrast_sensitivity(S)
    docs, (doc,), _ = calc.generate_mock_docs("highSNR", 1, RandomSeed=1)
    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.contrast_sensitivity"
    cell = next(
        d for d in docs[0] if d.document_properties.get("element", {}).get("type") == "spikes"
    )
    assert doc.dependency_value("element_id") == cell.id
    tunings = [
        S.database_search(ndi_query("base.id") == doc.dependency_value(f"contrasttuning_id_{k}"))[0]
        for k in (1, 2, 3)
    ]
    cs = p["contrastsensitivity_calc"]
    assert cs["spatial_frequencies"] == [0.05, 0.1, 0.2]
    assert np.shape(cs["sensitivity_RB"]) == (10, 3)
    assert np.shape(cs["parameters_RBNS"]) == (4, 3)
    strongest = max(
        (t.document_properties["contrast_tuning"] for t in tunings),
        key=lambda t: max(t["tuning_curve"]["mean"]),
    )
    np.testing.assert_array_equal(
        np.array(cs["sensitivity_RBN"])[:, 0], strongest["fit"]["naka_rushton_RBN_sensitivity"]
    )
    smallest = min(
        t.document_properties["contrast_tuning"]["significance"]["visual_response_anova_p"]
        for t in tunings
    )
    assert cs["visual_response_p_bonferroni"] == 3 * smallest
    assert (cs["is_modulated_response"], cs["response_type"]) == (0, "mean")

    h = calc.plot(doc, ax=plt.figure().add_subplot())
    np.testing.assert_array_equal(h["RBNS"].get_ydata(), cs["sensitivity_RBNS"][4])
    h["axes"].figure.canvas.draw()
    plt.close("all")


def test_contrast_sensitivity_self_test(tmp_path):
    expected, tolerances = stored_self_test(contrast_sensitivity, 1)
    S = ndi_session_dir("mock", tmp_path)
    _, (doc,), _ = contrast_sensitivity(S).generate_mock_docs("highSNR", 1, RandomSeed=1)
    assert_within_tolerances(doc.document_properties, expected, tolerances)


def test_contrast_sensitivity_needs_contrast_tuning(tmp_path):
    S = ndi_session_dir("mock", tmp_path)
    calc = contrast_sensitivity(S)
    docs, (doc,), _ = calc.generate_mock_docs("highSNR", 1)
    for tuning in S.database_search(ndi_query("").isa("contrasttuning_calc")):
        S.database_rm(tuning)
    parameters = {
        "input_parameters": {},
        "depends_on": [{"name": "element_id", "value": doc.dependency_value("element_id")}],
    }
    with pytest.raises(ValueError, match="no contrast tuning curve properties"):
        calc.calculate(parameters)
    # a document that is not an element with responses gives nothing
    parameters["depends_on"][0]["value"] = docs[0][0].id
    assert calc.calculate(parameters) == []


@pytest.mark.parametrize("label", ["contrast", "CONTRAST"])
def test_contrast_sensitivity_of_two_presentations(tmp_path, label):
    """Each document uses the responses to its own presentation, for any LABEL of contrast."""
    S = ndi_session_dir("mock", tmp_path)
    calc = contrast_sensitivity(S)
    docs, *_ = calc.generate_mock_docs("highSNR", 1, RandomSeed=1)

    def copy_of(original, scale=1, **dependencies):
        """A copy with other dependencies, and its responses times SCALE."""
        name = original.document_properties["document_class"]["class_name"]
        p = dict(original.document_properties[name])
        for key in p:
            if key.startswith(("response_mean", "individual_responses_real")):
                p[key] = (scale * np.array(p[key])).tolist()
        if name == "stimulus_tuningcurve":
            p["independent_variable_label"] = [label]
        doc = S.newdocument(name, **{name: p})
        for d in original.document_properties["depends_on"]:
            doc.set_dependency_value(d["name"], dependencies.get(d["name"], d["value"]))
        return doc

    def of_type(name):
        return [d for d in docs[0] if d.document_properties["document_class"]["class_name"] == name]

    (presentation,) = of_type("stimulus_presentation")
    (scalar,) = of_type("stimulus_response_scalar")
    second = copy_of(presentation)
    times = tmp_path / "presentation_time.bin"
    times.write_bytes(b"not read")
    second.add_file("presentation_time.bin", str(times))
    S.database_add(second)
    second_scalar = copy_of(scalar, stimulus_presentation_id=second.id)
    S.database_add(second_scalar)
    for curve in of_type("stimulus_tuningcurve"):
        S.database_add(copy_of(curve, 3, stimulus_response_scalar_id=second_scalar.id))
    contrast_tuning(S).run(DocExistsAction.REPLACE)

    parameters = calc.default_search_for_input_parameters()
    parameters["query"][0]["query"] = ndi_query("element.type") == "spikes"
    made = {
        d.dependency_value("stimulus_presentation_id"): d
        for d in calc.run(DocExistsAction.REPLACE, parameters)
    }
    assert made.keys() == {presentation.id, second.id}
    for shown, response, scale in ((presentation, scalar, 1), (second, second_scalar, 3)):
        doc = made[shown.id]
        assert doc.dependency_value("stimulus_response_scalar_id") == response.id
        maxima = doc.document_properties["contrastsensitivity_calc"]["parameters_RBN"][0]
        np.testing.assert_allclose(maxima, scale * np.array([10, 5, 1]), rtol=0.15)
