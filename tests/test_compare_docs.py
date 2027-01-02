"""The comparison of calculator documents in ndi.calc.vis.test."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from ndi.document import ndi_document

from ndi.calc.vis import test as compare
from tests.test_viz import ORIDIR, frequency

MATLAB = os.environ.get("NDICALC_VIS_MATLAB_PATH")
MODELS = {"RB": [10, 0.5], "RBN": [10, 0.5, 2], "RBNS": [10, 0.5, 2, 1]}
CONTRAST = {
    "properties": {"response_units": "Hz", "response_type": "mean"},
    "tuning_curve": {
        "contrast": [0, 1],
        "mean": [0, 10],
        "stddev": [1, 1],
        "stderr": [1, 1],
        "individual": [[0, 10], [0.2, 10.2]],
        "control_stddev": [1, 1],
        "control_stderr": [1, 1],
    },
    "significance": {"visual_response_anova_p": 0.1, "across_stimuli_anova_p": 0.1},
    "fitless": {"interpolated_c50": 0.5},
    "fit": {f"naka_rushton_{m}_parameters": p for m, p in MODELS.items()}
    | {
        f"naka_rushton_{m}_{name}": 1.0
        for m in MODELS
        for name in (
            "contrast",
            "values",
            "pref",
            "empirical_c50",
            "r2",
            "relative_max_gain",
            "saturation_index",
            "sensitivity",
        )
    },
}
SPEED = {
    "properties": {"response_units": "Hz", "response_type": "mean"},
    "tuning_curve": dict.fromkeys(
        (
            "spatial_frequency",
            "temporal_frequency",
            "mean",
            "stddev",
            "stderr",
            "individual",
            "control_stddev",
            "control_stderr",
        ),
        1.0,
    ),
    "significance": {"visual_response_anova_p": 0.1, "across_stimuli_anova_p": 0.1},
    "fit": {
        "Priebe_fit_parameters": [1, 2, 3, 4, 5, 6, 7],
        "Priebe_fit_spatial_frequencies": [1],
        "Priebe_fit_temporal_frequencies": [1],
        "Priebe_fit_values": [1],
        "Priebe_fit_speed_tuning_index": 1,
        "Priebe_fit_spatial_frequency_preference": 1,
        "Priebe_fit_temporal_frequency_preference": 1,
    },
}
SENSITIVITY = {
    "spatial_frequencies": [0.1, 0.2],
    "sensitivity_RB": [1, 2],
    "sensitivity_RBN": [1, 2],
    "sensitivity_RBNS": [1, 2],
    "response_varies_p_bonferroni": 0.1,
    "visual_response_p_bonferroni": 0.1,
    "is_modulated_response": 0,
    "response_type": "mean",
}
HARTLEY = {
    "stimulus_properties": {
        "M": 200,
        "L_max": 20,
        "K_max": 20,
        "sf_max": 3,
        "fps": 10,
        "color_high": [255, 255, 255],
        "color_low": [0, 0, 0],
        "rect": [0, 0, 20, 20],
    },
    "reconstruction_properties": {"T_coords": [0, 1], "X_coords": [1], "Y_coords": [1]},
}


def with_values(values, change):
    """A copy of VALUES with changes, {"part.field": value or function of the value}."""
    values = copy.deepcopy(values)
    for path, new in change.items():
        *parents, name = path.split(".")
        part = values
        for key in parents:
            part = part[key]
        part[name] = new(part[name]) if callable(new) else new
    return values


def run(function, part, values, scope, **change):
    """Compare VALUES with what CHANGE makes of them."""
    docs = []
    for v in (values, with_values(values, change.get("change", {}))):
        doc = ndi_document("base")
        doc.document_properties[part] = v
        docs.append(doc)
    return function(*docs, scope)


CASES = {
    "oridir": (compare.oridir_compare_docs, "orientation_direction_tuning", ORIDIR, 38, False),
    "contrast": (compare.contrast_tuning_compare_docs, "contrast_tuning", CONTRAST, 48, True),
    "sf": (
        compare.spatial_frequency_tuning_compare_docs,
        "spatial_frequency_tuning",
        None,
        51,
        True,
    ),
    "tf": (
        compare.temporal_frequency_tuning_compare_docs,
        "temporal_frequency_tuning",
        None,
        56,
        False,
    ),
    "speed": (compare.speed_tuning_compare_docs, "speed_tuning", SPEED, 22, True),
    "sensitivity": (
        compare.contrastsensitivity_calc_compare_docs,
        "contrastsensitivity_calc",
        SENSITIVITY,
        9,
        True,
    ),
    "hartley": (
        compare.hartley_reverse_correlation_compare_docs,
        "hartley_reverse_correlation",
        HARTLEY,
        11,
        True,
    ),
}


@pytest.fixture
def case(request):
    function, part, values, n, says = CASES[request.param]
    if values is None:
        values = frequency(part.removesuffix("_tuning"), [1, 8, 4])
        for name, fit in values.items():
            if name.startswith("fit"):
                fit.update({k: 1.0 for k in fit if k not in ("parameters",)})
                fit["parameters"] = [1, 2, 3, 4, 5]
        values["tuning_curve"].update(control_mean_stddev=1, control_mean_stderr=1)
    return function, part, values, n, says


@pytest.mark.parametrize("case", CASES, indirect=True)
def test_equal_documents(case, capsys):
    function, part, values, n, says = case
    scopes = ("highSNR", "lowSNR")
    if part in ("contrastsensitivity_calc", "hartley_reverse_correlation"):
        scopes = ("standard", "low_noise", "high_noise")
    for scope in scopes:
        b, errormsg = run(function, part, values, scope)
        assert b == [True] * n
        assert errormsg == [""] * n
        assert capsys.readouterr().out == ("No error\n" if says else "")
    with pytest.raises(ValueError, match="Unknown scope medium"):
        run(function, part, values, "medium")


EXCEED = "Differences in arrays of {} exceed the tolerance provided {}"


@pytest.mark.parametrize(
    ("case", "scope", "change", "expected"),
    [
        # each has a change that is within a tolerance, and some that are not
        (
            "oridir",
            "highSNR",
            {
                "fit.hwhh": 30,
                "vector.direction_preference": 91,
                "vector.orientation_preference": 91,
                "fit.double_gaussian_parameters": [0, 10, 101, 39, 4],
                "properties.response_type": "F1",
                "tuning_curve.individual": [[1, 10, 2, 4], [1, 10, 2, 5]],
                "tuning_curve.raw_individual": [[1, 10, 2, 4]] * 2,
                "tuning_curve.control_individual": [[0, 0, 0, 0]] * 2,
            },
            [
                EXCEED.format("direction preference", 0.1),
                EXCEED.format("double gaussian parameters #3", 10),
                "Expected response type of mean but observed F1",
                EXCEED.format("individual data row 2", 0.5),
            ],
        ),
        ("oridir", "highSNR", {"tuning_curve.mean": [1, 10, 2, 5]}, [EXCEED.format("mean", 1e-06)]),
        ("oridir", "lowSNR", {"tuning_curve.mean": [1, 10, 2, 5]}, []),
        (
            "contrast",
            "highSNR",
            {
                "fit.naka_rushton_RBNS_parameters": [10, 0.5, 2, 3],
                "fit.naka_rushton_RB_r2": 0.5,
                "fit.naka_rushton_RBN_sensitivity": 9,
            },
            [
                EXCEED.format("naka rushton RB r2", 0.1),
                EXCEED.format("naka rushton RBNS parameter 4", 0.1),
            ],
        ),
        (
            "contrast",
            "lowSNR",
            {"fit.naka_rushton_RB_r2": 0.5, "fit.naka_rushton_RBN_sensitivity": 1e9},
            [],
        ),
        (
            "contrast",
            "highSNR",
            {"significance.visual_response_anova_p": 0.3, "significance.across_stimuli_anova_p": 1},
            # as in MATLAB, a larger difference is accepted
            [EXCEED.format("visual response anova p", 0.1)],
        ),
        (
            "sf",
            "highSNR",
            {"fit_dog.Pref": 3.5, "fitless.Pref": 1.5, "fit_gausslog.Pref": 99},
            # as in MATLAB, gausslog is not compared; dog is, twice
            [EXCEED.format("fit_dog Pref", 2), EXCEED.format("fit_gausslog Pref", 2)],
        ),
        ("sf", "lowSNR", {"fit_dog.Pref": 3, "fitless.Pref": 1.5}, []),
        (
            "sf",
            "highSNR",
            {"fit_dog.parameters": [2.5, 2, 3, 4, 99]},
            [EXCEED.format("fit_gausslog parameter 1", 1)],
        ),
        (
            "tf",
            "highSNR",
            {
                "properties.response_units": "V",
                "fit_movshon_c.R2": 1.4,
                "fit_spline.H50": 2,
                "significance.across_stimuli_anova_p": None,
            },
            [
                "Expected response units of Hz but observed V",
                "Arrays of across_stimuli_anova_p do not have shared NaN indices",
                EXCEED.format("fit_spline H50", 0.5),
            ],
        ),
        (
            "speed",
            "lowSNR",
            {"fit.Priebe_fit_parameters": [1, 2, 3.5, 4, 5, 6.1, 99], "tuning_curve.mean": [1, 1]},
            [
                "Arrays of mean are not the same size.",
                EXCEED.format("Priebe fit parameters", 0.001),
            ],
        ),
        (
            "sensitivity",
            "standard",
            {"sensitivity_RBN": [1, 2.2]},
            [EXCEED.format("sensitivity_RBN", 0.1)],
        ),
        (
            "hartley",
            "low_noise",
            {
                "stimulus_properties.color_low": [0, 0, 1],
                "reconstruction_properties.T_coords": [0, 2],
            },
            [EXCEED.format("color low", 1e-06), EXCEED.format("T coords", 1e-06)],
        ),
    ],
    indirect=["case"],
)
def test_differences(case, scope, change, expected):
    function, part, values, _, _ = case
    b, errormsg = run(function, part, values, scope, change=change)
    if expected:
        assert b == [False] * len(expected)
        assert errormsg == expected
    else:
        assert all(b) and not any(errormsg)


def test_no_expected_p_value_matches_any():
    values = with_values(CONTRAST, {"significance.visual_response_anova_p": float("nan")})
    change = {"significance.visual_response_anova_p": 0.9}
    b, _ = run(
        compare.contrast_tuning_compare_docs, "contrast_tuning", values, "highSNR", change=change
    )
    assert all(b)


@pytest.mark.parametrize(
    ("case", "scope", "change", "number", "message"),
    [
        (
            "contrast",
            "highSNR",
            {"properties.response_units": "V"},
            38,
            "Expected response units in",
        ),
        ("sf", "highSNR", {"properties.response_type": "F1"}, 39, "Expected response type of mean"),
        ("speed", "highSNR", {"properties.response_units": "V"}, 18, "Expected response units in"),
        ("sensitivity", "standard", {"is_modulated_response": 1}, 8, "Is modulated response do"),
        ("sensitivity", "standard", {"response_type": "F1"}, 9, "Expected response type of mean"),
    ],
    indirect=["case"],
)
def test_what_stops_the_comparison(case, scope, change, number, message, capsys):
    function, part, values, _, _ = case
    b, errormsg = run(function, part, values, scope, change=change)
    n = len(b)
    assert b == [i != number for i in range(1, n + 1)]
    assert n == {"contrast_tuning": 39, "spatial_frequency_tuning": 39}.get(part, n)
    assert errormsg[number - 1].startswith(message)
    assert sum(map(bool, errormsg)) == 1
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not MATLAB, reason="NDICALC_VIS_MATLAB_PATH is not set")
@pytest.mark.parametrize(
    ("name", "calculator", "scope"),
    [
        ("oridir", "oridir_tuning", "highSNR"),
        ("contrast", "contrast_tuning", "highSNR"),
        ("sf", "spatial_frequency_tuning", "highSNR"),
        ("tf", "temporal_frequency_tuning", "highSNR"),
        ("speed", "speed_tuning", "highSNR"),
        ("sensitivity", "contrast_sensitivity", "standard"),
        ("hartley", "hartley", "standard"),
    ],
)
def test_matlab_documents(name, calculator, scope):
    """The fields that are compared are those of the documents that MATLAB made."""
    file = Path(MATLAB) / "+ndi/+calc/+vis/mock" / calculator / "mock.1.json"
    doc = SimpleNamespace(document_properties=json.loads(file.read_text()))
    b, errormsg = CASES[name][0](doc, doc, scope)
    assert all(b) and not any(errormsg)
