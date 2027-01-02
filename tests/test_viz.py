"""The tables and plots of ndi.viz, on small sessions made here."""

# ruff: noqa: N803, N806

from __future__ import annotations

import copy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from ndi.document import ndi_document  # noqa: E402
from ndi.element_timeseries import ndi_element_timeseries  # noqa: E402
from ndi.query import ndi_query  # noqa: E402
from ndi.session.dir import ndi_session_dir  # noqa: E402
from ndi.subject import ndi_subject  # noqa: E402
from vlt.math.bandwidth import bandwidth  # noqa: E402

from ndi.viz import (  # noqa: E402
    bigtable,
    modulationIndex,
    plot_resp_sftf,
    selectRowsByModulationIndex,
    vis,
)
from ndi.viz import fun as viz_fun  # noqa: E402
from ndi.viz.vis._lme import lme_category  # noqa: E402

PURPOSE = "Purpose: Assessing direction tuning"
TERMS = "https://openminds.ebrains.eu/controlledTerms/"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# selectRowsByModulationIndex, as in MATLAB's testSelectRowsByModulationIndex


@pytest.fixture
def paired():
    """A simple cell (id 1 and 2), a complex cell (3 and 4), and a row with no partner (5)."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "x.TC.modulationIndex": [1.5, 1.5, 0.5, 0.5, np.nan],
            "x.properties.response_type": ["mean", "F1", "mean", "F1", "mean"],
        }
    )


@pytest.mark.parametrize("multiple", [True, False])
def test_select_rows(paired, multiple):
    T_out, T_F0, T_F1 = selectRowsByModulationIndex(
        paired, allowMultipleModulationIndexFilters=multiple
    )
    assert T_out["id"].tolist() == [2, 3]
    assert T_F0["id"].tolist() == [1, 3]
    assert T_F1["id"].tolist() == [2, 4]
    assert set(T_F0["x.properties.response_type"]) == {"mean"}
    assert set(T_F1["x.properties.response_type"]) == {"F1"}


def test_select_rows_by_several_columns(paired):
    paired["y.TC.modulationIndex"] = [np.nan, np.nan, 2, 2, 0]
    with pytest.raises(ValueError, match="Could not find response column y.properties"):
        selectRowsByModulationIndex(paired)
    paired["y.properties.response_type"] = paired["x.properties.response_type"]
    T_out, T_F0, _ = selectRowsByModulationIndex(paired)
    assert T_out["id"].tolist() == [2, 3, 4, 5]
    assert T_F0["id"].tolist() == [1, 3, 5]
    with pytest.raises(ValueError, match="multiple columns"):
        selectRowsByModulationIndex(paired, allowMultipleModulationIndexFilters=False)
    T_out, *_ = selectRowsByModulationIndex(
        paired,
        allowMultipleModulationIndexFilters=False,
        modulationIndexColumn="y.TC.modulationIndex",
    )
    assert T_out["id"].tolist() == [4, 5]
    with pytest.warns(UserWarning, match="modulationIndexColumn is ignored"):
        selectRowsByModulationIndex(paired, modulationIndexColumn="y.TC.modulationIndex")


# modulationIndex


def responses(rows):
    """A table of (element, type, time, responses)."""
    return pd.DataFrame(
        {
            "depends_on_element_id": [r[0] for r in rows],
            "base.session_id": "s",
            "document_class.class_name": "c",
            "document_class.class_version": 1,
            "base.datestamp": [f"2026-01-01T00:{r[2]:02d}:00.000Z" for r in rows],
            "x.properties.response_type": [r[1] for r in rows],
            "x.TC.mean": [r[3] for r in rows],
        }
    )


def test_modulation_index():
    T = responses(
        [
            ("simple", "mean", 0, [1, 5]),
            ("simple", "F1", 0, [0, 15]),  # F1 is the largest: 2*15/(15+5)
            ("complex", "MEAN", 0, [20, 4]),
            ("complex", "f1", 0, [5, 8]),  # the mean is: 2*5/(5+20)
            ("alone", "mean", 0, [1, 2]),
            ("zero", "mean", 0, [0, 0]),
            ("zero", "F1", 0, [0, 0]),
            ("negative", "mean", 0, [1, -4]),
            ("negative", "F1", 0, [0, 6]),  # 12/2 = 6
        ]
    )
    result = modulationIndex(T)
    assert "x.TC.modulationIndex" not in T.columns
    np.testing.assert_allclose(
        result["x.TC.modulationIndex"], [1.5, 1.5, 0.4, 0.4, np.nan, 0, 0, 2, 2]
    )
    assert modulationIndex(T, restrictToZeroTwo=False)["x.TC.modulationIndex"].iloc[-1] == 6
    T_out, *_ = selectRowsByModulationIndex(result)
    assert T_out["depends_on_element_id"].tolist() == ["simple", "complex", "zero", "negative"]


def test_modulation_index_uses_the_pair_closest_in_time():
    T = responses(
        [
            ("a", "mean", 0, [1]),
            ("a", "mean", 30, [3]),
            ("a", "F1", 29, [1]),
            ("b", "F1", 2, [1]),
            ("b", "mean", 1, [1]),
        ]
    )
    np.testing.assert_allclose(modulationIndex(T)["x.TC.modulationIndex"], [np.nan, 0.5, 0.5, 1, 1])
    # with fewer columns to group by, b is another response of the same cell
    index = modulationIndex(T, rowPairConstantColumns=["base.session_id"])["x.TC.modulationIndex"]
    np.testing.assert_allclose(index, [np.nan, 0.5, 0.5, np.nan, np.nan])


def test_modulation_index_needs_its_columns():
    T = responses([("a", "mean", 0, [1])])
    with pytest.raises(ValueError, match="base.datestamp"):
        modulationIndex(T.drop(columns="base.datestamp"))
    with pytest.raises(ValueError, match="grouping columns are missing"):
        modulationIndex(T, rowPairConstantColumns=["nothing"])
    with pytest.raises(ValueError, match="Could not automatically find"):
        modulationIndex(T.drop(columns="x.TC.mean"))
    with pytest.raises(ValueError, match="multiple columns"):
        modulationIndex(T.assign(**{"y.TC.mean": T["x.TC.mean"]}))
    with pytest.raises(ValueError, match='"z" was not found'):
        modulationIndex(T, responseTypeColumn="z")


def test_plot_resp_sftf():
    def doc(values):
        made = ndi_document("stimulus_tuningcurve")
        made.document_properties["stimulus_tuningcurve"].update(
            independent_variable_value=[0, 90, 180, 270], response_mean=values
        )
        return made

    curves = [[doc([1, 2, 3, 4]), doc([0, 1, 0, 1])], [doc([8, 0, 0, 0]), doc([0, 0, 0, 2])]]
    h = plot_resp_sftf(None, curves)
    assert h["axes"].get_title() == "Max value: 8"
    assert len(h["axes"].lines) == 8
    # column 1 begins one step of 90 degrees after the last angle of column 0
    np.testing.assert_allclose(h["lines"][2].get_xdata(), [360, 450, 540, 630])
    np.testing.assert_allclose(h["lines"][3].get_ydata(), [1.1, 1.1, 1.1, 1.35])
    np.testing.assert_allclose(h["zero_lines"][1].get_ydata(), 1.1)
    assert h["zero_lines"][0].get_linestyle() == "--"
    curves[1][1].document_properties["stimulus_tuningcurve"]["independent_variable_value"] = [
        *(0, 45, 90, 135)
    ]
    with pytest.raises(ValueError, match="All angles are not equal"):
        plot_resp_sftf(None, curves)


# a session with cells that have mean and F1 responses


ORIDIR = {
    "properties": {"coordinates": "compass", "response_units": "Hz", "response_type": "mean"},
    "tuning_curve": {
        "direction": [0, 90, 180, 270],
        "mean": [1, 10, 2, 4],
        "stddev": [0.5, 0.5, 0.5, 0.5],
        "stderr": [0.25, 0.25, 0.25, 0.25],
        "individual": [[1, 10, 2, 4]],
        "raw_individual": [[1, 10, 2, 4]],
        "control_individual": [[0, 0, 0, 0]],
    },
    "significance": {"visual_response_anova_p": 0.01, "across_stimuli_anova_p": 0.02},
    "vector": {
        "circular_variance": 0.3,
        "direction_circular_variance": 0.4,
        "Hotelling2Test": 0.1,
        "orientation_preference": 90,
        "direction_preference": 90,
        "direction_hotelling2test": 0.1,
        "dot_direction_significance": 0.2,
    },
    "fit": {
        "double_gaussian_parameters": [0, 10, 90, 20, 4],
        "double_gaussian_fit_angles": [0, 1],
        "double_gaussian_fit_values": [0, 0],
        "orientation_angle_preference": 90,
        "direction_angle_preference": 90,
        "hwhh": 23.5,
        "orientation_preferred_orthogonal_ratio": 1,
        "direction_preferred_null_ratio": 2,
        "orientation_preferred_orthogonal_ratio_rectified": 1,
        "direction_preferred_null_ratio_rectified": 2,
    },
}


def frequency(kind, mean):
    empty = ndi_document(f"{kind}_tuning_calc").document_properties[f"{kind}_tuning"]
    values = copy.deepcopy(empty)
    values["properties"] = {"response_units": "Hz", "response_type": "mean"}
    values["tuning_curve"].update(
        {
            kind: [1, 2, 4],
            "mean": mean,
            "stddev": [1, 1, 1],
            "stderr": [1, 1, 1],
            "individual": [mean],
            "control_mean": [1, 2, 3],
            "control_stddev": [0, 0, 0],
            "control_stderr": [0, 0, 0],
        }
    )
    values["significance"] = {"visual_response_anova_p": 0.01, "across_stimuli_anova_p": 0.02}
    values["fitless"].update(L50=1, Pref=2, H50=4)
    values["fit_dog"].update(L50=1.5, Pref=2.5, H50=3, parameters=[0, 5, 1, 2, 3])
    return values


class Cells:
    """A session with cells, each with a mean and an F1 response to one stimulus."""

    def __init__(self, path, label="angle"):
        self.S = ndi_session_dir("mock", path)
        self.label = label
        subject = ndi_subject("mouse@nosuchlab.org", "").newdocument()
        self.S.database_add(subject)
        self.subject_id = subject.id
        self.stimulator = self.element("stimulator", 1, "stimulator")

    def element(self, name, reference, kind="spikes"):
        made = ndi_element_timeseries(
            session=self.S,
            name=name,
            reference=reference,
            type=kind,
            direct=False,
            subject_id=self.subject_id,
        )
        if not self.S.database_search(ndi_query("base.id") == made.id):
            self.S.database_add(made.newdocument())
        return made

    def add(self, doc_type, dependencies, **properties):
        doc = self.S.newdocument(doc_type)
        for key, value in properties.items():
            doc.document_properties[key] = value
        for name, value in dependencies.items():
            doc.set_dependency_value(name, value, error_if_not_found=False)
        self.S.database_add(doc)
        return doc

    def epoch(self, epoch, *purposes):
        for name, term in purposes:
            self.add(
                "metadata/openminds_stimulus",
                {"stimulus_element_id": self.stimulator.id},
                epochid={"epochid": epoch},
                openminds={
                    "openminds_type": TERMS + term,
                    "openminds_id": "",
                    "matlab_type": "",
                    "fields": {"name": name},
                },
            )

    def results(self, cell, doc_type, part, values, epoch="t1", types=("mean", "F1"), sizes=(1, 1)):
        """Results of a calculator for each response type, with the responses times SIZES."""
        other = self.stimulator.id  # stands in for documents that are not read
        made = {}
        for response_type, size in zip(types, sizes, strict=True):
            n = 4
            stored = [size * 1.0] * n
            scalar = self.add(
                "stimulus_response_scalar",
                {
                    "element_id": cell.id,
                    "stimulator_id": self.stimulator.id,
                    "stimulus_presentation_id": other,
                    "stimulus_control_id": other,
                    "stimulus_response_scalar_parameters_id": other,
                },
                stimulus_response={"stimulator_epochid": epoch, "element_epochid": epoch},
                stimulus_response_scalar={
                    "response_type": response_type,
                    "responses": {
                        "stimid": [1, 2, 3, 4],
                        "response_real": stored,
                        "response_imaginary": [0] * n,
                        "control_response_real": [0] * n,
                        "control_response_imaginary": [0] * n,
                    },
                },
            )
            zeros = [[0, 0], [0, 0]]
            curve_values = {
                "independent_variable_label": [self.label],
                "independent_variable_value": [0, 90],
                "stimid": [1, 2],
                "response_units": "Hz",
                "response_mean": [0, size],
                "response_stddev": [0, 0],
                "response_stderr": [0, 0],
                "individual_responses_real": [[0, 0], [size, size]],
                "individual_responses_imaginary": zeros,
                "stimulus_presentation_number": [[1, 3], [2, 4]],
                "control_stimid": [3],
                "control_response_mean": [0, 0],
                "control_response_stddev": [0, 0],
                "control_response_stderr": [0, 0],
                "control_individual_responses_real": zeros,
                "control_individual_responses_imaginary": zeros,
            }
            curve = self.add(
                "stimulus_tuningcurve",
                {"stimulus_response_scalar_id": scalar.id, "element_id": cell.id},
                stimulus_tuningcurve=curve_values,
            )
            here = copy.deepcopy(values)
            here["properties"]["response_type"] = response_type
            here["tuning_curve"]["mean"] = [size * v for v in here["tuning_curve"]["mean"]]
            made[response_type] = self.add(
                doc_type,
                {"stimulus_tuningcurve_id": curve.id, "element_id": cell.id},
                **{part: here},
            )
        return made


@pytest.fixture
def two_cells(tmp_path):
    cells = Cells(tmp_path)
    made = []
    for name, sizes in (("ctx_1", (1, 3)), ("ctx_2", (2, 1))):
        cell = cells.element(name, 1)
        made.append(
            (
                cell,
                cells.results(
                    cell, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR, sizes=sizes
                ),
            )
        )
    cells.element("ctx_3", 1)  # has no results
    return cells, made


def test_tuning_curve_struct(two_cells):
    cells, made = two_cells
    options = {
        "tuning_curve_search_string": "angle",
        "fit_doc_type": "oridirtuning_calc",
        "fit_type_property": "orientation_direction_tuning",
    }
    docs = bigtable.tuning_curve_struct(cells.S, "ctx", 1, **options)
    order = [d.document_properties["element"]["name"] for d in docs["element_docs"]]
    assert sorted(order) == ["ctx_1", "ctx_2"]
    best = dict(zip(order, [d.id for d in docs["best_fit_docs"]], strict=True))
    assert best == {"ctx_1": made[0][1]["F1"].id, "ctx_2": made[1][1]["mean"].id}
    i = order.index("ctx_1")
    assert [d.id for d in docs["individual_fit_docs"][i]] == [
        made[0][1]["mean"].id,
        made[0][1]["F1"].id,
    ]
    assert docs["f1f0"][i] == {
        "f0": 1,
        "f1": 3,
        "f1f0_ratio": 3,
        "f1f0_2f1overf1f0": 1.5,
    }
    only = bigtable.tuning_curve_struct(
        cells.S, "ctx_1", 1, search_query=ndi_query("base.id") == made[0][1]["mean"].id, **options
    )
    assert [d.id for d in only["best_fit_docs"]] == [made[0][1]["mean"].id]
    with pytest.raises(ValueError, match="No elements of type spikes"):
        bigtable.tuning_curve_struct(cells.S, "ctx", 2, **options)


def test_tuning_curve_dir(two_cells):
    cells, made = two_cells
    T = bigtable.tuning_curve_dir(cells.S, "ctx", 1, "young").set_index("element_name")
    assert list(T.columns[:3]) == ["condition_name", "element_full_name", "element_reference"]
    assert T["condition_name"].tolist() == ["young", "young"]
    row = T.loc["ctx_1"]
    assert row["element_full_name"] == "ctx_1 | 1"
    assert row["subject_name"] == "mouse@nosuchlab.org"
    assert row["element_doc_id"] == made[0][0].id
    assert row["best_DIR_response_type"] == row["F1_DIR_response_type"] == "F1"
    assert row["best_DIR_tuning_curve_doc"] == made[0][1]["F1"].id
    assert row["mean_DIR_tuning_curve_doc"] == made[0][1]["mean"].id
    assert row["best_DIR_empirical_max_response_value"] == 30
    assert row["mean_DIR_empirical_max_response_value"] == 10
    assert row["mean_DIR_empirical_max_response_location"] == 90
    assert row["mean_DIR_empirical_min_response_location"] == 0
    assert (row["mean_DIR_low_x_value"], row["mean_DIR_high_x_value"]) == (0, 270)
    assert row["mean_DIR_x_values"] == "[0;90;180;270]"
    assert row["mean_DIR_stderr_values"] == "[0.25;0.25;0.25;0.25]"
    assert row["mean_DIR_empirical_control_individual"] == "[0 0 0 0]"
    assert row["mean_DIR_f1f0_ratio"] == row["F1_DIR_f1f0_ratio"] == 3
    assert row["mean_DIR_vector_circular_variance"] == 0.3
    assert row["mean_DIR_fit_hwhh"] == 23.5
    assert row["mean_DIR_fit_double_gaussian_parameters"] == "[0;10;90;20;4]"
    assert T.loc["ctx_2", "best_DIR_response_type"] == "mean"

    with pytest.raises(ValueError, match="No matching tuning curves"):
        bigtable.tuning_curve_dir(cells.S, "ctx", 1, "young", "contrast")
    with pytest.raises(ValueError, match="No matching tuning curves"):
        bigtable.tuning_curve_dir(cells.S, "ctx_3", 1, "young")


def test_tuning_curve_dir2(two_cells):
    cells, made = two_cells
    T = bigtable.tuning_curve_dir2(cells.S, "ctx", 1, "young").set_index("element_name")
    row = T.loc["ctx_1"]
    assert row["condition_name"] == "young"
    assert row["best_DIR_base.id"] == row["F1_DIR_base.id"] == made[0][1]["F1"].id
    assert row["best_DIR_f0"] == 1 and row["best_DIR_f1"] == 3
    assert row["mean_DIR_depends_on_element_id"] == made[0][0].id
    assert row["mean_DIR_oridir.vector.circular_variance"] == 0.3
    assert row["mean_DIR_oridir.sig.visual_response_anova_p"] == 0.01
    resp = [c for c in T.columns if c.startswith("mean_DIR_resp_") and "response_type" in c]
    assert [row[c] for c in resp] == ["mean"]


def test_a_cell_without_one_of_the_response_types(two_cells):
    cells, _ = two_cells
    cell = cells.element("ctx_4", 1)
    args = (cell, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR)
    cells.results(*args, types=("mean",), sizes=(1,))
    with pytest.raises(ValueError, match=r"ctx_4 \| 1 has no oridirtuning_calc document of its F1"):
        bigtable.tuning_curve_dir(cells.S, "ctx", 1, "young")
    T = bigtable.tuning_curve_dir(cells.S, "ctx_4", 1, "young")
    assert T["mean_DIR_response_type"].tolist() == ["mean"]
    assert not [c for c in T.columns if c.startswith("F1")]


@pytest.mark.parametrize("kind", ["spatial", "temporal"])
def test_tuning_curve_frequency(tmp_path, kind):
    label = {"spatial": "Spatial Frequency (best DIR)", "temporal": "Temporal_Frequency"}[kind]
    short, kind = f"{kind[0]}f", f"{kind}_frequency"
    cells = Cells(tmp_path, label)
    cell = cells.element("ctx_1", 1)
    values = frequency(kind, [-1, 8, 4])
    made = cells.results(cell, f"{kind}_tuning_calc", f"{kind}_tuning", values)
    function = getattr(bigtable, f"tuning_curve_{short}")
    (row,) = function(cells.S, "ctx", 1, "old").to_dict("records")
    best = f"best_{short}_"
    assert row["condition_name"] == "old"
    assert row[best + "empirical_low_pass_index"] == 0  # the response is negative
    assert row[best + "empirical_high_pass_index"] == 0.5
    assert row[best + "empirical_control_mean"] == 2
    assert row[best + "ultimate_method"] == "dog_fit"
    assert row[best + "ultimate_Pref"] == 2.5
    assert row[best + "fitless_bandwidth"] == bandwidth(1, 4)
    assert [row[f"{best}fit_dog_{k}"] for k in ("offset", "a1", "b1", "a2", "b2")] == [
        0,
        5,
        1,
        2,
        3,
    ]
    (row2,) = getattr(bigtable, f"tuning_curve_{short}2")(cells.S, "ctx", 1, "old").to_dict(
        "records"
    )
    assert row2[f"best_{short}_base.id"] in {d.id for d in made.values()}
    assert row2[f"mean_{short}_{short.upper()}_tuning.fitless.Pref"] == 2

    # a preferred frequency that is not among the stimuli is not believed
    made["mean"].document_properties[f"{kind}_tuning"]["fit_dog"]["Pref"] = 5
    scalar = ndi_document("stimulus_response_scalar")
    s = bigtable.freq_struct(
        made["mean"],
        scalar,
        "mean",
        {"f0": 1, "f1": 2, "f1f0_ratio": 2, "f1f0_2f1overf1f0": 4 / 3},
        property_name=f"{kind}_tuning",
        x_axis_name=kind,
    )
    assert (s["ultimate_method"], s["ultimate_Pref"], s["ultimate_H50"]) == ("empirical", 2, 4)
    assert s["f1_empirical"] == 2


@pytest.mark.parametrize("version", ["", "2"])
@pytest.mark.parametrize("short", ["dir", "sf", "tf"])
def test_acceptable_response_types(tmp_path, short, version):
    label, doc_type, part, values = {
        "dir": ("angle", "oridirtuning_calc", "orientation_direction_tuning", ORIDIR),
        "sf": (
            "Spatial Frequency (best DIR)",
            "spatial_frequency_tuning_calc",
            "spatial_frequency_tuning",
            frequency("spatial_frequency", [1, 8, 4]),
        ),
        "tf": (
            "Temporal_Frequency",
            "temporal_frequency_tuning_calc",
            "temporal_frequency_tuning",
            frequency("temporal_frequency", [1, 8, 4]),
        ),
    }[short]
    cells = Cells(tmp_path, label)
    cells.results(cells.element("ctx_1", 1), doc_type, part, values)
    function = getattr(bigtable, f"tuning_curve_{short}{version}")
    T = function(cells.S, "ctx", 1, "old", acceptable_response_types=["F1"])
    name = "resp_SRC.response_type" if version else "response_type"
    prefix = "DIR" if short == "dir" else short
    assert T[f"best_{prefix}_{name}"].tolist() == ["F1"]
    assert T[f"F1_{prefix}_{name}"].tolist() == ["F1"]
    assert not [c for c in T.columns if c.startswith("mean_")]


@pytest.mark.parametrize("kind", ["spatial_frequency", "temporal_frequency"])
@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ([1, 2, 3, 4], [0, 1, 2, 3, 4]),
        ([6, 1, 2, 3, 4], [6, 1, 2, 3, 4]),
        ([0], [np.nan] * 5),  # the fit failed
        ([], [np.nan] * 5),
    ],
)
def test_the_parameters_of_the_difference_of_gaussians(kind, stored, expected):
    doc = ndi_document(f"{kind}_tuning_calc")
    values = frequency(kind, [1, 8, 4])
    values["fit_dog"]["parameters"] = stored
    doc.document_properties[f"{kind}_tuning"] = values
    f1f0 = {"f0": 1, "f1": 2, "f1f0_ratio": 2, "f1f0_2f1overf1f0": 4 / 3}
    s = bigtable.freq_struct(
        doc, doc, "mean", f1f0, property_name=f"{kind}_tuning", x_axis_name=kind
    )
    found = [s[f"fit_dog_{k}"] for k in ("offset", "a1", "b1", "a2", "b2")]
    np.testing.assert_array_equal(found, expected)


def test_contrast_struct():
    doc = ndi_document("contrasttuning_calc")
    info = doc.document_properties["contrast_tuning"]
    info["tuning_curve"] = {
        "contrast": [0.5, 0.1, 1],
        "mean": [3, 1, 2],
        "stddev": [1, 1, 1],
        "stderr": [1, 1, 1],
    }
    info["significance"] = {"visual_response_anova_p": 0.01, "across_stimuli_anova_p": None}
    info["fitless"] = {"interpolated_c50": 0.2}
    info["fit"] = {"naka_rushton_RB_parameters": [1, 0.5], "naka_rushton_RB_c50": 0.5}
    s = bigtable.contrast_struct(doc, doc, "mean", None, prefix="C_")
    assert (s["C_low_x_value"], s["C_high_x_value"]) == (0.1, 1)
    assert s["C_empirical_max_response_location"] == 0.5
    assert s["C_mean_values"] == "[3;1;2]"
    assert s["C_fitless_interpolated_c50"] == 0.2
    assert s["C_fit_naka_rushton_RB_parameters"] == "[1;0.5]"
    assert s["C_fit_naka_rushton_RB_c50"] == 0.5
    assert s["C_empirical_control_individual"] == 0
    assert np.isnan(s["C_f1f0_ratio"]) and np.isnan(s["C_across_stimuli_anova_p"])


def test_element_subject(two_cells):
    cells, made = two_cells
    T = bigtable.element_subject(cells.S, "spikes")
    assert sorted(T["element_name"]) == ["ctx_1", "ctx_2", "ctx_3"]
    assert set(T["subject_name"]) == {"mouse@nosuchlab.org"}
    assert set(T["element_subject_id"]) == {cells.subject_id}
    assert "subject_id" not in T.columns
    renamed = bigtable.prependvarnames(T, "a_")
    assert list(renamed.columns) == [f"a_{c}" for c in T.columns]


# documents by the purpose of the stimulus


def test_stimulus_purpose(tmp_path):
    cells = Cells(tmp_path)
    cell = cells.element("ctx_1", 1)
    cells.epoch("t1", (PURPOSE, "StimulationPurpose"), ("Visual", "StimulationApproach"))
    cells.epoch("t2", ("Visual", "StimulationApproach"))
    cells.epoch("t3", (PURPOSE, "Species"))  # not a purpose or approach
    args = (cell, "oridirtuning_calc", "orientation_direction_tuning", ORIDIR)
    made = {epoch: cells.results(*args, epoch=epoch) for epoch in ("t1", "t2", "t3")}

    def epochs(purpose):
        docs = viz_fun.stimuluspurpose2stimulusresponse(cells.S, purpose)
        return sorted(
            d.document_properties["stimulus_response"]["stimulator_epochid"] for d in docs
        )

    assert epochs(PURPOSE) == ["t1", "t1"]
    assert epochs("Visual") == ["t1", "t1", "t2", "t2"]
    assert epochs(["Visual", PURPOSE]) == ["t1", "t1"]
    assert epochs("nothing") == epochs("") == []

    both = viz_fun.stimuluspurpose2tuning(
        cells.S, "Visual", ["is_visual"], "angle", "oridirtuning_calc", ["mean", "F1"]
    )
    assert sorted(both["stim_resp_type"]) == ["F1", "F1", "mean", "mean"]
    T = viz_fun.stimuluspurpose2tuning(
        cells.S, "Visual", ["is_visual"], "angle", "oridirtuning_calc", "mean"
    )
    assert T["stim_resp_type"].tolist() == ["mean", "mean"]
    assert T["is_visual"].tolist() == [1, 1]
    found = dict(zip(T["stim_epoch"], T["fit_doc_id"], strict=True))
    assert found == {"t1": made["t1"]["mean"].id, "t2": made["t2"]["mean"].id}
    for row in T.itertuples():
        assert row.stim_resp_doc.id == row.stim_resp_id
        assert row.tune_doc.dependency_value("stimulus_response_scalar_id") == row.stim_resp_id
        assert row.stim_resp_element_id == cell.id
    assert T.columns.tolist() == [
        "stim_resp_id",
        "stim_resp_element_id",
        "stim_resp_type",
        "stim_epoch",
        "stim_resp_doc_index",
        "stim_resp_doc",
        "tune_doc_id",
        "tune_doc_index",
        "tune_doc",
        "fit_doc_id",
        "fit_doc_index",
        "fit_doc",
        "is_visual",
    ]

    for function in (bigtable.dir_struct, "ndi.viz.bigtable.dir_struct"):
        features = bigtable.stimtunefitT2features(T, function)
        assert features["tuning_curve_doc"].tolist() == T["fit_doc_id"].tolist()
        assert features["empirical_max_response_value"].tolist() == [10, 10]
        assert features["stim_epoch"].tolist() == T["stim_epoch"].tolist()

    with pytest.raises(ValueError, match="Rows with no tune_stim_resp_dependency"):
        viz_fun.stimuluspurpose2tuning(
            cells.S, "Visual", ["v"], "contrast", "oridirtuning_calc", ["mean"]
        )


# comparisons of conditions


def population(columns, seed=0, effect=2.0):
    """Cells of 6 animals in each of 2 conditions; old cells have larger values by EFFECT."""
    rng = np.random.default_rng(seed)
    rows = []
    for condition in ("young", "old"):
        for animal in range(6):
            own = rng.normal(0, 0.5)
            for _ in range(5 + animal):
                value = 5 + own + effect * (condition == "old") + rng.normal()
                rows.append(
                    {"condition": condition, "animal": f"{condition}{animal}"}
                    | {c: f(value) for c, f in columns.items()}
                )
    return pd.DataFrame(rows)


def log_likelihood(y, X, Z, beta, sigma_group, sigma):
    V = sigma_group**2 * Z @ Z.T + sigma**2 * np.eye(len(y))
    r = y - X @ beta
    return -0.5 * (len(y) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r))


def test_lme_category():
    T = population({"Y": float})
    T.loc[0, "Y"] = np.nan
    model = lme_category(T, "condition", "Y", lambda y: y, "young", "animal")
    assert model.categories == ["young", "old"]
    used = T.dropna()
    y = used["Y"].to_numpy()
    X = np.column_stack([np.ones(len(y)), used["condition"] == "old"]).astype(float)
    names = list(model.random_effects)
    Z = (used["animal"].to_numpy()[:, None] == np.array(names)).astype(float)

    def at(beta=model.estimate, sigma_group=model.sigma_group, sigma=model.sigma):
        return log_likelihood(y, X, Z, np.asarray(beta), sigma_group, sigma)

    # it is the maximum of the likelihood, written out in full
    assert model.log_likelihood == pytest.approx(at())
    assert model.sigma_group > 0.05
    for step in (-0.01, 0.01):
        assert at(beta=model.estimate + [step, 0]) < at()
        assert at(beta=model.estimate + [0, step]) < at()
        assert at(sigma_group=model.sigma_group + step) < at()
        assert at(sigma=model.sigma + step) < at()
    V = model.sigma_group**2 * Z @ Z.T + model.sigma**2 * np.eye(len(y))
    covariance = np.linalg.inv(X.T @ np.linalg.solve(V, X))
    np.testing.assert_allclose(model.standard_error, np.sqrt(np.diag(covariance)), rtol=1e-6)
    effects = model.sigma_group**2 * Z.T @ np.linalg.solve(V, y - X @ model.estimate)
    np.testing.assert_allclose(list(model.random_effects.values()), effects, atol=1e-9)
    assert model.degrees_of_freedom == len(y) - 2
    assert model.p_value[1] < 0.001
    with pytest.raises(ValueError, match="No category found named middle"):
        lme_category(T, "condition", "Y", lambda y: y, "middle", "animal")


def test_lme_category_with_no_difference_between_groups():
    T = pd.DataFrame(
        {"c": ["a"] * 4 + ["b"] * 4, "g": list("1122") + list("3344"), "Y": [1, 3, 1, 3] * 2}
    )
    model = lme_category(T, "c", "Y", lambda y: y, "a", "g")
    assert model.sigma_group == 0
    np.testing.assert_allclose(model.estimate, [2, 0], atol=1e-12)
    np.testing.assert_allclose(model.p_value[1], 1)
    # ordinary least squares, with the maximum likelihood estimate of the variance
    np.testing.assert_allclose(model.standard_error, [np.sqrt(1 / 4), np.sqrt(1 / 2)])


def test_plot_tf():
    columns = {
        "best_tf_visual_response_anova_p": lambda v: 0.01,
        "best_tf_empirical_low_pass_index": lambda v: v / 10,
        "best_tf_ultimate_Pref": lambda v: 10 ** (v / 10),
        "best_tf_fitless_bandwidth": lambda v: 2 * v,
        "best_tf_empirical_high_pass_index": lambda v: v,
        "best_tf_empirical_max_response_value": lambda v: v,
    }
    T = population(columns)
    T.loc[len(T)] = ["old", "ignored", 0.5, 1e3, 1e3, 1e3, 1e3, 1e3]
    stats = vis.plot_tf(T, "condition", "young", "animal")
    assert [f.get_label() for f in stats["figures"]] == ["TF_1", "TF_2"]
    assert [len(f.axes) for f in stats["figures"]] == [4, 1]
    assert stats["Y_values"][1] == "best_tf_ultimate_Pref"
    axes = [ax for f in stats["figures"] for ax in f.axes]
    assert [ax.get_ylabel() for ax in axes] == stats["Y_labels"]
    for i, ax in enumerate(axes):
        assert [t.get_text() for t in ax.get_xticklabels()] == ["young", "old"]
        models = stats["lme_" if i == 2 else "lme"]
        p = [float(v) for v in ax.get_title().removeprefix("P < ").split()]
        np.testing.assert_allclose(p, models[i].p_value, rtol=1e-3)
        dots = [line for line in ax.lines if line.get_marker() == "o"]
        assert len(dots) == 12  # the 6 animals of each condition, without the cell with P = 0.5
        assert sum(line.get_xdata().size for line in dots) == len(T) - 1

    dots = [line for line in axes[2].lines if line.get_marker() == "o"]
    shown = np.concatenate([line.get_ydata() for line in dots])
    assert shown.max() == 8  # the bandwidth is clipped
    assert axes[1].get_yscale() == "log" and axes[0].get_yscale() == "linear"
    # the means are those of the model, in the units of the data
    model = stats["lme"][1]
    wide = [line for line in axes[1].lines if line.get_linewidth() == 4]
    np.testing.assert_allclose(
        [line.get_ydata()[0] for line in wide[::2]],
        10 ** np.array([model.estimate[0], model.estimate.sum()]),
    )
    narrow = [line for line in axes[1].lines if line.get_linewidth() == 2]
    assert len(narrow) == 12 and narrow[0].get_color() == (1, 1, 0)


@pytest.mark.parametrize(
    ("function", "significance", "columns", "tags"),
    [
        (
            vis.plot_sf,
            "F1_sf_visual_response_anova_p",
            [
                "F1_sf_empirical_low_pass_index",
                "F1_sf_ultimate_Pref",
                "F1_sf_fitless_bandwidth",
                "F1_sf_empirical_high_pass_index",
                "F1_sf_empirical_max_response_value",
            ],
            ["SF_1", "SF_2"],
        ),
        (
            vis.plot_oridir,
            "F1_DIR_visual_response_anova_p",
            [
                "F1_DIR_vector_circular_variance",
                "F1_DIR_vector_direction_circular_variance",
                "F1_DIR_empirical_max_response_value",
            ],
            ["DIR_1"],
        ),
        (
            vis.plot_tf2,
            "F1_tf_TF_tuning.sig.visual_response_anova_p",
            [
                "F1_tf_TF_tuning.fit_movshon.Pref",
                "F1_tf_TF_tuning.fitless.low_pass_index",
                "F1_tf_TF_tuning.fitless.high_pass_index",
                "F1_tf_TF_tuning.fit_movshon.bandwidth",
                "F1_tf_TF_tuning.abs.fit_movshon.bandwidth",
                "F1_tf_TF_tuning.abs.fit_movshon.L50",
                "F1_tf_TF_tuning.abs.fit_movshon.H50",
                "F1_tf_TF_tuning.fit_movshon.L50",
                "F1_tf_TF_tuning.fit_movshon.H50",
            ],
            ["TF_1", "TF_2", "TF_3"],
        ),
        (
            vis.plot_sf2,
            "F1_sf_SF_tuning.sig.visual_response_anova_p",
            [
                "F1_sf_SF_tuning.fit_movshon.Pref",
                "F1_sf_SF_tuning.fitless.low_pass_index",
                "F1_sf_SF_tuning.fitless.high_pass_index",
                "F1_sf_SF_tuning.fitless.bandwidth",
                "F1_sf_SF_tuning.abs.fitless.bandwidth",
            ],
            ["SF_1", "SF_2"],
        ),
        (
            vis.plot_oridir2,
            "F1_DIR_oridir.sig.visual_response_anova_p",
            [
                "F1_DIR_oridir.vector.circular_variance",
                "F1_DIR_oridir.vector.direction_circular_variance",
            ],
            ["DIR_1"],
        ),
    ],
)
def test_other_comparisons(function, significance, columns, tags):
    T = population({significance: lambda v: 0.01} | dict.fromkeys(columns, abs))
    stats = function(T, "condition", "young", "animal", prefix="F1", colors=[(0, 0, 0), (1, 0, 0)])
    assert stats["Y_values"] == columns
    assert [f.get_label() for f in stats["figures"]] == tags
    flipped = function in (vis.plot_oridir, vis.plot_oridir2)  # 1 - circular variance
    assert np.sign(stats["lme"][0].estimate[1]) == (-1 if flipped else 1)
    assert stats["figures"][0].axes[0].lines[-4].get_color() in ((1, 0, 0), (1, 1, 0))


def test_plot_respmag():
    columns = {
        "best_tf_TF_tuning.sig.visual_response_anova_p": lambda v: 0.01,
        "best_tf_TF_tuning.TC.mean": lambda v: [-v / 10, 1, v],
        "best_tf_TF_tuning.TC.control_mean": lambda v: [0, v, 100],
    }
    T = population(columns)
    stats = vis.plot_respmag(T, "condition", "young", "animal")
    largest = np.array([v[2] for v in T["best_tf_TF_tuning.TC.mean"]])
    for model, expected in zip(
        stats["lme"], (largest + 0.1, largest / 10 + 0.1, largest + 0.1), strict=True
    ):
        np.testing.assert_allclose(model.data["original_data"], expected)
        np.testing.assert_allclose(model.data["value"], np.log10(expected))
    (fig,) = stats["figures"]
    assert fig.get_label() == "respmag_1"
    p = float(fig.axes[0].get_title().split()[-1])
    assert p == pytest.approx(stats["lme_"][0].p_value[1], rel=1e-3)


def test_a_model_that_cannot_be_fit():
    T = population(
        {
            "best_sf_visual_response_anova_p": lambda v: 0.01,
            "best_sf_empirical_low_pass_index": abs,
            "best_sf_ultimate_Pref": lambda v: 0.0,  # has no logarithm
        }
    )
    with (
        pytest.warns(UserWarning, match="LME non-ranked calculation failed"),
        pytest.raises(ValueError, match="best_sf_ultimate_Pref has values that are infinite"),
    ):
        vis.plot_sf(T, "condition", "young", "animal")
