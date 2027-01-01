"""The speed tuning calculators, in an NDI session and against MATLAB's results."""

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

from ndi.calc.vis import speed_tuning, speed_tuning_bootstrap  # noqa: E402

MOCKS = (
    Path(os.environ.get("NDICALC_VIS_MATLAB_PATH", "")) / "+ndi/+calc/+vis/mock/speed_tuning"
    if os.environ.get("NDICALC_VIS_MATLAB_PATH")
    else None
)


@pytest.fixture
def make_session(tmp_path):
    """A function that makes a session with the tuning curve of a mock cell."""

    def make(calculator, index, control=(0.0, 0.0, 0.0, 0.0, 0.0), noise=0.02):
        S = ndi_session_dir("mock", tmp_path)  # noqa: N806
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
        _, _, x, r = calculator(None).generate_mock_parameters("highSNR", index)
        x, r = x[:-1], r[:-1]
        n = r.size
        control = np.asarray(control, float)
        trials = r[:, None] + noise * np.random.default_rng(0).normal(size=(n, control.size))
        zeros = np.zeros_like(trials).tolist()
        curve = {
            "independent_variable_label": ["spatial_frequency,temporal_frequency"],
            "independent_variable_value": x.tolist(),
            "stimid": [[k + 1] for k in range(n)],
            "response_mean": r.tolist(),
            "response_stddev": [0] * n,
            "response_stderr": [0] * n,
            "individual_responses_real": (trials + control).tolist(),
            "individual_responses_imaginary": zeros,
            "stimulus_presentation_number": [[k + 1] * control.size for k in range(n)],
            "control_stimid": [[n + 1]] * n,
            "control_response_mean": [0] * n,
            "control_response_stddev": [0] * n,
            "control_response_stderr": [0] * n,
            "control_individual_responses_real": np.tile(control, (n, 1)).tolist(),
            "control_individual_responses_imaginary": zeros,
            "response_units": "spikes/s",
        }
        tuning = add(
            "stimulus/stimulus_tuningcurve",
            {"element_id": cell.id, "stimulus_response_scalar_id": scalar.id},
            **{f"stimulus_tuningcurve.{k}": v for k, v in curve.items()},
        )
        return S, cell, tuning, trials

    return make


def test_speed_tuning(make_session):
    S, cell, tuning, trials = make_session(speed_tuning, 1, control=[1.0, 2, 3, 4, 5])
    calc = speed_tuning(S)
    (made,) = calc.run(DocExistsAction.REPLACE)
    # it is in the database, and running again does not make another
    (doc,) = S.database_search(ndi_query("").isa("speedtuning_calc"))
    assert doc.id == made.id == calc.run(DocExistsAction.NO_ACTION)[0].id
    assert doc.dependency_value("element_id") == cell.id
    assert doc.dependency_value("stimulus_tuningcurve_id") == tuning.id
    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.speed_tuning"
    assert p["speedtuning_calc"]["input_parameters"] == {"min_xi": 0, "max_xi": 1}

    st = p["speed_tuning"]
    assert st["properties"] == {"response_units": "spikes/s", "response_type": "mean"}
    # the control is subtracted trial by trial, and its spread divides by n-1
    np.testing.assert_allclose(np.transpose(st["tuning_curve"]["individual"]), trials)
    assert st["tuning_curve"]["control_stddev"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    P = calc.mock_cells[0]  # noqa: N806
    np.testing.assert_allclose(st["fit"]["Priebe_fit_parameters"], P, atol=0.05)
    assert st["fit_no_speed"]["Priebe_fit_parameters"][2] == 0
    assert st["fit_fullspeed"]["Priebe_fit_parameters"][2] == 1
    assert st["fit"]["Priebe_fit_temporal_frequencies"][:2] != [0.01, 0.01]
    assert st["fit"]["Priebe_fit_spatial_frequencies"][:14] == [0.01] * 14

    h = calc.plot(doc, fig=plt.figure())
    assert h["axes"][1].get_title().startswith("Speed tuning:0.")
    assert h["axes"][0].get_title() == f"{cell.elementstring()} epoch1 mean"
    h["figure"].canvas.draw()
    plt.close("all")


def test_speed_tuning_needs_its_input(make_session):
    S, *_ = make_session(speed_tuning, 1)
    with pytest.raises(ValueError, match="Could not find"):
        speed_tuning(S).calculate({"input_parameters": {}, "depends_on": []})


@pytest.mark.parametrize("index", range(1, 19))
def test_speed_tuning_against_matlab(index):
    """The fits of MATLAB's self-tests, from the responses MATLAB fit."""
    from vis.speed import fit_priebe_triplet, tuningfunc

    if MOCKS is None:
        pytest.skip("NDICALC_VIS_MATLAB_PATH is not set")
    st = json.loads((MOCKS / f"mock.{index}.json").read_text())["speed_tuning"]
    curve = st["tuning_curve"]
    _, _, x, r = speed_tuning(None).generate_mock_parameters("highSNR", index)
    sf, tf = np.array(curve["spatial_frequency"]), np.array(curve["temporal_frequency"])
    # the same stimuli, in some order, and nearly the same responses
    assert sorted(zip(sf, tf, strict=True)) == sorted(map(tuple, x[:-1]))
    P = speed_tuning.mock_cells[index - 1]  # noqa: N806
    np.testing.assert_allclose(curve["mean"], tuningfunc(sf, tf, P), atol=0.25)

    f, f_no, f_full, stats = fit_priebe_triplet(sf, tf, curve["mean"])
    for name, suffix, found in (
        ("fit", "", f),
        ("fit_no_speed", "_no_speed", f_no),
        ("fit_fullspeed", "_fullspeed", f_full),
    ):
        expected = st[name]
        # never a worse fit than MATLAB's; MATLAB's is sometimes a worse one
        assert stats["sse" + suffix] <= expected["sse"] * (1 + 1e-6)
        if stats["sse" + suffix] < expected["sse"] * (1 - 1e-6):
            continue
        np.testing.assert_allclose(
            tuningfunc(sf, tf, found),
            tuningfunc(sf, tf, expected["Priebe_fit_parameters"]),
            atol=5e-3,  # MATLAB stops refining earlier
        )
        assert stats["r_squared" + suffix] == pytest.approx(expected["r_squared"], abs=1e-6)
        if name == "fit":
            np.testing.assert_allclose(found, expected["Priebe_fit_parameters"], atol=1e-3)
        else:
            assert stats["partial_r2" + suffix] == pytest.approx(expected["partial_r2"], abs=1e-3)
            assert stats[f"nested_F{suffix}_p_value"] == pytest.approx(
                expected["Priebe_fit_nested_F_test_p_value"], abs=1e-3
            )


def test_speed_tuning_bootstrap(make_session):
    S, *_ = make_session(speed_tuning_bootstrap, 2, noise=0.5)
    calc = speed_tuning_bootstrap(S)
    parameters = calc.default_search_for_input_parameters()
    parameters["input_parameters"].update(numBootstrap=50, deltaSpeedTuned=[0.25, 0.5])
    calc.run(DocExistsAction.REPLACE, parameters)
    (doc,) = S.database_search(ndi_query("").isa("speedtuning_bootstrap_calc"))
    p = doc.document_properties
    assert p["app"]["name"] == "ndi.calc.vis.speed_tuning_bootstrap"
    assert p["ngrid"]["data_dim"] == [50, 9]
    B = calc.read_bootstrap_fits(doc)  # noqa: N806
    assert B.shape == (50, 9)
    assert np.all((B[:, 8] > 0.9) & (B[:, 8] <= 1))  # the r-squared column
    ix = p["speed_tuning_bootstrap"]["indexes"]
    assert ix["xi"]["estimate"] == pytest.approx(1, abs=0.1)
    assert ix["xi"]["bootstrapMedian"] == pytest.approx(np.median(B[:, 2]))
    assert ix["inseparable"]["differentFrom0"] == 1
    assert ix["speedTuned"]["equivalence"] == [1, 1]
    assert p["speed_tuning_bootstrap"]["bootstrap"]["trials_per_condition_median"] == 5

    again = calc.recompute_indexes(doc, deltaInseparable=[0.1, 0.2, 0.3])
    assert again["inseparable"]["minimumEffect"].shape == (3,)
    assert again["speedTuned"]["equivalence"].shape == (2,)
    assert again["xi"]["estimate"] == pytest.approx(ix["xi"]["estimate"], abs=1e-12)

    h = calc.plot(doc, ax=plt.figure().add_subplot())
    assert sum(bar.get_height() for bar in h["histogram"]) == pytest.approx(1)
    h["axes"].figure.canvas.draw()
    plt.close("all")


def test_bootstrap_input_parameters():
    ip = speed_tuning_bootstrap.complete_input_parameters(
        {"numBootstrap": 50, "deltaSpeedTuned": [[0.25], [0.5]]}
    )
    assert (ip["numBootstrap"], ip["deltaSpeedTuned"], ip["alpha"]) == (50, [0.25, 0.5], 0.05)
    with pytest.warns(UserWarning, match="too small"):
        speed_tuning_bootstrap.complete_input_parameters({"numBootstrap": 20})
    with pytest.warns(UserWarning, match="interior"):
        speed_tuning_bootstrap.complete_input_parameters({"min_xi": 0, "max_xi": 1})
    trials = speed_tuning_bootstrap.trials_matrix([[1, 2, 3], [4, 5], [], 6])
    np.testing.assert_array_equal(
        trials, [[1, 2, 3], [4, 5, np.nan], [np.nan] * 3, [6, np.nan, np.nan]]
    )
